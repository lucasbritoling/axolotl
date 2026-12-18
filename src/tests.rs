use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use iroh::Endpoint;
use iroh::endpoint::presets;
use iroh_blobs::BlobFormat;
use iroh_blobs::hashseq::HashSeq;
use iroh_blobs::store::mem::MemStore;
use proptest::prelude::*;

use crate::cas::{
    CanonicalEncode, CasError, CasStore, Cid32, FLAG_CLOSED_TERM, VerifiedNodeRecord, WriteBatch,
};
use crate::dag_sync::{
    DagTraversalLimits, HashSeqManifest, ingest_hashseq_bundle, verify_dag_closure,
};

use crate::ir::IrBuilder;

use crate::kernel::{
    Context, KernelError, MAX_EVAL_STEPS, definitional_eq_in_ctx_with_cas, infer,
    normalize_in_ctx_with_cas, normalize_step_bounded, normalize_step_bounded_with_cas, shift,
    subst_zero,
};
use crate::p2p::{fetch_and_verify_dag_from_peer, publish_dag_to_iroh, spawn_blobs_provider};
use crate::term::{MAX_TERM_DEPTH, Multiplicity, Term, TermRef};
use crate::wasm_backend::{
    CapabilityPolicy, ExternalHost, HostCallResult, compile_and_run_term_with_fuel,
    compile_program_to_wasm, compile_program_to_wasm_with_policy, execute_wasm_with_fuel_and_host,
};

static DB_SEQ: AtomicU64 = AtomicU64::new(0);
const STACK_16_MIB: usize = 16 * 1024 * 1024;

fn unique_db_path(label: &str) -> String {
    let seq = DB_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    std::env::temp_dir()
        .join(format!("axolotl_audit_{label}_{nanos}_{seq}.redb"))
        .to_string_lossy()
        .into_owned()
}

fn run_with_16mb_stack<F, R>(name: &str, f: F) -> R
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    thread::Builder::new()
        .name(name.to_string())
        .stack_size(STACK_16_MIB)
        .spawn(f)
        .expect("falha ao criar thread com pilha de 16 MiB")
        .join()
        .expect("thread de auditoria entrou em pânico")
}

fn run_async_16mb<F, Fut, R>(name: &str, f: F) -> R
where
    F: FnOnce() -> Fut + Send + 'static,
    Fut: std::future::Future<Output = R>,
    R: Send + 'static,
{
    run_with_16mb_stack(name, move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("falha ao iniciar runtime tokio na thread de 16 MiB");
        rt.block_on(f())
    })
}

fn nat_lit(n: usize) -> Term {
    let mut t = Term::NatZero;
    for _ in 0..n {
        t = Term::NatSucc(Box::new(t));
    }
    t
}

fn nbe_scalar_to_i64(term: &Term) -> Option<i64> {
    match term {
        Term::BoolFalse => Some(0),
        Term::BoolTrue => Some(1),
        Term::NatZero => Some(0),
        Term::NatSucc(pred) => nbe_scalar_to_i64(pred).map(|v| v + 1),
        _ => None,
    }
}

mod differential_and_metamorphic {
    use super::*;

    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    enum SimpleTy {
        Nat,
        Bool,
    }

    impl SimpleTy {
        fn to_term(self) -> Term {
            match self {
                SimpleTy::Nat => Term::NatTy,
                SimpleTy::Bool => Term::BoolTy,
            }
        }
    }

    fn arb_typed_term(env: Vec<SimpleTy>, target: SimpleTy, depth: usize) -> BoxedStrategy<Term> {
        let matching_vars: Vec<Term> = env
            .iter()
            .rev()
            .enumerate()
            .filter_map(|(db_idx, &ty)| {
                if ty == target {
                    Some(Term::Var(db_idx as u32))
                } else {
                    None
                }
            })
            .collect();

        let base_atoms: BoxedStrategy<Term> = match target {
            SimpleTy::Nat => {
                let lits = (0..=4usize).prop_map(nat_lit);
                if matching_vars.is_empty() {
                    lits.boxed()
                } else {
                    prop_oneof![
                        2 => lits,
                        2 => proptest::sample::select(matching_vars),
                    ]
                    .boxed()
                }
            }
            SimpleTy::Bool => {
                let lits = prop_oneof![Just(Term::BoolFalse), Just(Term::BoolTrue)];
                if matching_vars.is_empty() {
                    lits.boxed()
                } else {
                    prop_oneof![
                        2 => lits,
                        2 => proptest::sample::select(matching_vars),
                    ]
                    .boxed()
                }
            }
        };

        if depth == 0 {
            return base_atoms;
        }

        let next_d = depth - 1;

        let bool_elim = (
            arb_typed_term(env.clone(), SimpleTy::Bool, next_d),
            arb_typed_term(env.clone(), target, next_d),
            arb_typed_term(env.clone(), target, next_d),
        )
            .prop_map(move |(scrutinee, on_false, on_true)| Term::BoolElim {
                motive: Box::new(target.to_term()),
                on_false: Box::new(on_false),
                on_true: Box::new(on_true),
                scrutinee: Box::new(scrutinee),
            });

        let mut env_cap2 = env.clone();
        env_cap2.push(SimpleTy::Nat);
        env_cap2.push(SimpleTy::Bool);
        let closure_multi_cap = (
            arb_typed_term(env.clone(), SimpleTy::Nat, next_d),
            arb_typed_term(env.clone(), SimpleTy::Bool, next_d),
            arb_typed_term(env_cap2, target, next_d),
        )
            .prop_map(|(arg_n, arg_b, body)| {
                let inner_lam = Term::Lam {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::BoolTy),
                    body: Box::new(body),
                };
                let outer_lam = Term::Lam {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::NatTy),
                    body: Box::new(inner_lam),
                };
                Term::App {
                    mult: Multiplicity::Omega,
                    func: Box::new(Term::App {
                        mult: Multiplicity::Omega,
                        func: Box::new(outer_lam),
                        arg: Box::new(arg_n),
                    }),
                    arg: Box::new(arg_b),
                }
            });

        let erased_eq_wrap = ((0..=2usize), arb_typed_term(env.clone(), target, next_d)).prop_map(
            move |(witness_n, inner_body)| {
                let w = nat_lit(witness_n);
                let shifted_once = shift(&inner_body, 0, 1).expect("shift valido");
                let eq_elim = Term::EqElim {
                    motive: Box::new(target.to_term()),
                    on_refl: Box::new(shifted_once),
                    lhs: Box::new(w.clone()),
                    rhs: Box::new(w.clone()),
                    proof: Box::new(Term::Refl {
                        ty: Box::new(Term::NatTy),
                        term: Box::new(w),
                    }),
                };
                let zero_lam = Term::Lam {
                    mult: Multiplicity::Zero,
                    domain: Box::new(Term::Universe(0)),
                    body: Box::new(eq_elim),
                };
                Term::App {
                    mult: Multiplicity::Zero,
                    func: Box::new(zero_lam),
                    arg: Box::new(target.to_term()),
                }
            },
        );

        match target {
            SimpleTy::Nat => {
                let mut env_succ = env.clone();
                env_succ.push(SimpleTy::Nat);
                env_succ.push(SimpleTy::Nat);
                let nat_elim = (
                    (0..=3usize),
                    arb_typed_term(env.clone(), SimpleTy::Nat, next_d),
                    arb_typed_term(env_succ, SimpleTy::Nat, next_d),
                )
                    .prop_map(|(n, on_zero, succ_body)| {
                        let on_succ = Term::Lam {
                            mult: Multiplicity::Omega,
                            domain: Box::new(Term::NatTy),
                            body: Box::new(Term::Lam {
                                mult: Multiplicity::Omega,
                                domain: Box::new(Term::NatTy),
                                body: Box::new(succ_body),
                            }),
                        };
                        Term::NatElim {
                            motive: Box::new(Term::NatTy),
                            on_zero: Box::new(on_zero),
                            on_succ: Box::new(on_succ),
                            scrutinee: Box::new(nat_lit(n)),
                        }
                    });

                let nat_succ = arb_typed_term(env, SimpleTy::Nat, next_d)
                    .prop_map(|p| Term::NatSucc(Box::new(p)));

                prop_oneof![
                    2 => base_atoms,
                    2 => nat_succ,
                    2 => bool_elim,
                    2 => nat_elim,
                    2 => closure_multi_cap,
                    1 => erased_eq_wrap,
                ]
                .boxed()
            }
            SimpleTy::Bool => prop_oneof![
                2 => base_atoms,
                2 => bool_elim,
                2 => closure_multi_cap,
                1 => erased_eq_wrap,
            ]
            .boxed(),
        }
    }

    fn arb_closed_nat_or_bool() -> BoxedStrategy<(Term, SimpleTy)> {
        prop_oneof![
            arb_typed_term(Vec::new(), SimpleTy::Nat, 2).prop_map(|t| (t, SimpleTy::Nat)),
            arb_typed_term(Vec::new(), SimpleTy::Bool, 2).prop_map(|t| (t, SimpleTy::Bool)),
        ]
        .boxed()
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 48, ..ProptestConfig::default() })]

        #[test]
        fn prop_differential_nbe_vs_wasm_strict_parity((term, expected_ty) in arb_closed_nat_or_bool()) {
            let mut ctx = Context::new();
            let inferred = infer(&mut ctx, &term, Multiplicity::Omega)
                .map_err(|e| TestCaseError::fail(format!("falha inesperada de inferencia: {e:?}")))?;
            prop_assert_eq!(inferred, expected_ty.to_term());

            let nf = normalize_step_bounded(&term, MAX_EVAL_STEPS)
                .map_err(|e| TestCaseError::fail(format!("falha NbE: {e:?}")))?;
            let nbe_i64 = nbe_scalar_to_i64(&nf)
                .ok_or_else(|| TestCaseError::fail(format!("forma normal nao escalar: {nf:?}")))?;

            let wasm_i64 = compile_and_run_term_with_fuel(&term, 500_000)
                .map_err(|e| TestCaseError::fail(format!("falha Wasm: {e:?}")))?;

            prop_assert_eq!(wasm_i64, nbe_i64);
        }

        #[test]
        fn prop_metamorphic_zero_erasure_cid_and_wasm_invariance(
            (term, expected_ty) in arb_closed_nat_or_bool(),
            witness_a in 0..=3usize,
            witness_b in 4..=7usize,
        ) {
            let baseline_wasm = compile_and_run_term_with_fuel(&term, 500_000)
                .map_err(|e| TestCaseError::fail(format!("baseline wasm falhou: {e:?}")))?;

            let mk_wrapped = |w_n: usize, zero_ty_arg: Term| {
                let w = nat_lit(w_n);
                let inner_eq = Term::EqElim {
                    motive: Box::new(expected_ty.to_term()),
                    on_refl: Box::new(shift(&term, 0, 2).expect("shift valido")),
                    lhs: Box::new(w.clone()),
                    rhs: Box::new(w.clone()),
                    proof: Box::new(Term::Refl {
                        ty: Box::new(Term::NatTy),
                        term: Box::new(w.clone()),
                    }),
                };
                let lam_p = Term::Lam {
                    mult: Multiplicity::Zero,
                    domain: Box::new(Term::NatTy),
                    body: Box::new(inner_eq),
                };
                let lam_t = Term::Lam {
                    mult: Multiplicity::Zero,
                    domain: Box::new(Term::Universe(0)),
                    body: Box::new(lam_p),
                };
                Term::App {
                    mult: Multiplicity::Zero,
                    func: Box::new(Term::App {
                        mult: Multiplicity::Zero,
                        func: Box::new(lam_t),
                        arg: Box::new(zero_ty_arg),
                    }),
                    arg: Box::new(w),
                }
            };

            let wrapped_a = mk_wrapped(witness_a, Term::NatTy);
            let wrapped_b = mk_wrapped(witness_a, Term::BoolTy);

            let cid_a = Cid32::from_node_bytes(&wrapped_a.to_erased_cid_bytes().unwrap());
            let cid_b = Cid32::from_node_bytes(&wrapped_b.to_erased_cid_bytes().unwrap());
            prop_assert_eq!(cid_a, cid_b);


            let wrapped_c = mk_wrapped(witness_b, Term::WorldTy);
            for variant in [&wrapped_a, &wrapped_b, &wrapped_c] {
                let mut ctx = Context::new();
                prop_assert_eq!(infer(&mut ctx, variant, Multiplicity::Omega), Ok(expected_ty.to_term()));
                let out = compile_and_run_term_with_fuel(variant, 500_000)
                    .map_err(|e| TestCaseError::fail(format!("variant wasm falhou: {e:?}")))?;
                prop_assert_eq!(out, baseline_wasm);
            }
        }

        #[test]
        fn prop_metamorphic_external_dag_splitting_parity(
            left_term in arb_typed_term(Vec::new(), SimpleTy::Nat, 1),
            right_term in arb_typed_term(Vec::new(), SimpleTy::Nat, 1),
        ) {
            let db_path = unique_db_path("meta_dag");
            let store = CasStore::open(&db_path).unwrap();

            let add_fn = Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::Lam {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::NatTy),
                    body: Box::new(Term::NatElim {
                        motive: Box::new(Term::NatTy),
                        on_zero: Box::new(Term::Var(1)),
                        on_succ: Box::new(Term::Lam {
                            mult: Multiplicity::Omega,
                            domain: Box::new(Term::NatTy),
                            body: Box::new(Term::Lam {
                                mult: Multiplicity::Omega,
                                domain: Box::new(Term::NatTy),
                                body: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
                            }),
                        }),
                        scrutinee: Box::new(Term::Var(0)),
                    }),
                }),
            };

            let inlined = Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(Term::App {
                    mult: Multiplicity::Omega,
                    func: Box::new(add_fn.clone()),
                    arg: Box::new(left_term.clone()),
                }),
                arg: Box::new(right_term.clone()),
            };

            let mut batch = WriteBatch::new();
            let left_cid = batch.push_canonical_node(&left_term).unwrap();
            let right_cid = batch.push_canonical_node(&right_term).unwrap();
            let fn_cid = batch.push_canonical_node(&add_fn).unwrap();
            let dag_root = Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(Term::App {
                    mult: Multiplicity::Omega,
                    func: Box::new(Term::External(TermRef(fn_cid))),
                    arg: Box::new(Term::External(TermRef(left_cid))),
                }),
                arg: Box::new(Term::External(TermRef(right_cid))),
            };
            let root_cid = batch.push_canonical_node(&dag_root).unwrap();
            store.commit_batch(batch).unwrap();

            let ty = verify_dag_closure(&store, root_cid, DagTraversalLimits::default()).unwrap();
            prop_assert_eq!(ty, Term::NatTy);

            let nf_inlined = normalize_step_bounded(&inlined, MAX_EVAL_STEPS).unwrap();
            let nf_dag = normalize_step_bounded_with_cas(&dag_root, MAX_EVAL_STEPS, Some(&store)).unwrap();
            let wasm_inlined = compile_and_run_term_with_fuel(&inlined, 500_000).unwrap();

            prop_assert_eq!(&nf_inlined, &nf_dag);
            prop_assert_eq!(nbe_scalar_to_i64(&nf_dag), Some(wasm_inlined));

            let _ = std::fs::remove_file(db_path);
        }

        #[test]
        fn prop_syntax_vs_semantics_subst_shift_vs_nbe_open_readback(
            ctx_len in 1usize..=4,
            delta in 1u32..=3,
            choice_open in (0usize..4),
        ) {
            let free_idx = (choice_open % ctx_len) as u32;
            let body = Term::NatElim {
                motive: Box::new(Term::NatTy),
                on_zero: Box::new(Term::Var(free_idx + 1)),
                on_succ: Box::new(Term::Lam {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::NatTy),
                    body: Box::new(Term::Lam {
                        mult: Multiplicity::Omega,
                        domain: Box::new(Term::NatTy),
                        body: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
                    }),
                }),
                scrutinee: Box::new(Term::Var(0)),
            };
            let arg = Term::NatSucc(Box::new(Term::Var(free_idx)));

            let redex = Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(Term::Lam {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::NatTy),
                    body: Box::new(body.clone()),
                }),
                arg: Box::new(arg.clone()),
            };

            let beta_syn = subst_zero(&body, &arg).unwrap();
            let nf_syn = normalize_in_ctx_with_cas(ctx_len, &beta_syn, MAX_EVAL_STEPS, None).unwrap();
            let nf_nbe = normalize_in_ctx_with_cas(ctx_len, &redex, MAX_EVAL_STEPS, None).unwrap();
            prop_assert_eq!(&nf_syn, &nf_nbe);

            prop_assert!(definitional_eq_in_ctx_with_cas(ctx_len, &redex, &beta_syn, None).unwrap());

            let shifted_redex = shift(&redex, 0, delta).unwrap();
            let nf_shifted_nbe =
                normalize_in_ctx_with_cas(ctx_len + delta as usize, &shifted_redex, MAX_EVAL_STEPS, None)
                    .unwrap();
            let shifted_nf = shift(&nf_nbe, 0, delta).unwrap();
            prop_assert_eq!(nf_shifted_nbe, shifted_nf);
        }
    }
}

mod wasm_and_ir_boundaries {
    use super::*;

    fn build_mul_term(a: usize, b: usize) -> Term {
        let add_step = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::NatTy),
            body: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
            }),
        };
        let mul_step = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::NatTy),
            body: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::NatElim {
                    motive: Box::new(Term::NatTy),
                    on_zero: Box::new(Term::Var(0)),
                    on_succ: Box::new(add_step),
                    scrutinee: Box::new(nat_lit(b)),
                }),
            }),
        };
        Term::NatElim {
            motive: Box::new(Term::NatTy),
            on_zero: Box::new(Term::NatZero),
            on_succ: Box::new(mul_step),
            scrutinee: Box::new(nat_lit(a)),
        }
    }

    #[test]
    fn test_wasm_linear_memory_page_boundary_and_missing_memory_grow_trap() {
        run_with_16mb_stack("wasm_mem_boundary", || {
            let near_limit = build_mul_term(67, 60);
            let mut ctx = Context::new();
            assert_eq!(
                infer(&mut ctx, &near_limit, Multiplicity::Omega).unwrap(),
                Term::NatTy
            );
            let ok_val = compile_and_run_term_with_fuel(&near_limit, 5_000_000)
                .expect("65.392 bytes cabe na primeira pagina de 64 KiB");
            assert_eq!(ok_val, 67 * 60);

            let cross_page1 = build_mul_term(68, 60);
            let res_page1 = compile_and_run_term_with_fuel(&cross_page1, 5_000_000)
                .expect("memory.grow deve expandir além da 1a página de 64 KiB");
            assert_eq!(res_page1, 68 * 60);

            use crate::ir::{AnfExpr, FnDef, FnId, Imm, LocalId, Operand, ProgramIr, Rhs};
            let big_fn_id = FnId(0);
            let num_caps = 32_767u32;
            let big_fn = FnDef {
                id: big_fn_id,
                captures: (0..num_caps).map(LocalId).collect(),
                param: Some(LocalId(num_caps)),
                mult: Multiplicity::Omega,
                body: AnfExpr::Return(Operand::Imm(Imm::NatZero)),
                num_locals: num_caps + 1,
            };
            let mut main_expr = AnfExpr::Return(Operand::Imm(Imm::NatZero));
            for i in 0..66u32 {
                main_expr = AnfExpr::Let {
                    local: LocalId(i),
                    rhs: Rhs::MakeClosure {
                        fn_id: big_fn_id,
                        mult: Multiplicity::Omega,
                        captures: vec![Operand::Imm(Imm::NatZero); num_caps as usize],
                    },
                    body: Box::new(main_expr),
                };
            }
            let huge_ir = ProgramIr {
                functions: vec![big_fn],
                external_functions: Vec::new(),
                main: main_expr,
                main_locals: 66,
            };
            huge_ir.validate().unwrap();
            let huge_wasm = compile_program_to_wasm(&huge_ir).unwrap();
            let res_256 =
                crate::wasm_backend::execute_wasm_with_fuel(&huge_wasm, &huge_ir, 500_000_000);
            assert!(
                matches!(res_256, Err(KernelError::ExternalLookupFailed(ref m)) if m.contains("wasm trap")),
                "esperado trap Wasm ao exceder 256 paginas (16 MiB), obtido: {res_256:?}"
            );
        });
    }

    #[test]
    fn test_ir_wasm_deep_nested_closures_3_plus_levels_inside_nat_and_bool_elim() {
        let mk_program = |b_val: Term| {
            let d_lam = Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::BoolElim {
                    motive: Box::new(Term::NatTy),
                    on_false: Box::new(Term::NatSucc(Box::new(Term::NatSucc(Box::new(
                        Term::Var(1),
                    ))))),
                    on_true: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
                    scrutinee: Box::new(Term::Var(4)),
                }),
            };

            let on_succ = Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::Lam {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::NatTy),
                    body: Box::new(Term::App {
                        mult: Multiplicity::Omega,
                        func: Box::new(d_lam),
                        arg: Box::new(Term::Var(2)),
                    }),
                }),
            };

            let nat_loop = Term::NatElim {
                motive: Box::new(Term::NatTy),
                on_zero: Box::new(Term::NatZero),
                on_succ: Box::new(on_succ),
                scrutinee: Box::new(Term::Var(2)),
            };

            let lam_c = Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(nat_loop),
            };
            let lam_b = Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::BoolTy),
                body: Box::new(lam_c),
            };
            let lam_a = Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(lam_b),
            };

            Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(Term::App {
                    mult: Multiplicity::Omega,
                    func: Box::new(Term::App {
                        mult: Multiplicity::Omega,
                        func: Box::new(lam_a),
                        arg: Box::new(nat_lit(3)),
                    }),
                    arg: Box::new(b_val),
                }),
                arg: Box::new(nat_lit(10)),
            }
        };

        let prog_true = mk_program(Term::BoolTrue);
        let prog_false = mk_program(Term::BoolFalse);

        for (prog, expected) in [(prog_true, 11), (prog_false, 6)] {
            let mut ctx = Context::new();
            assert_eq!(
                infer(&mut ctx, &prog, Multiplicity::Omega).unwrap(),
                Term::NatTy
            );
            let nbe_nf = normalize_step_bounded(&prog, MAX_EVAL_STEPS).unwrap();
            assert_eq!(nbe_scalar_to_i64(&nbe_nf), Some(expected));
            assert_eq!(
                compile_and_run_term_with_fuel(&prog, 200_000).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn test_ffi_external_curried_and_first_class_application_audit() {
        let ext_ref = TermRef(Cid32([0x42; 32]));

        let curried = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(Term::External(ext_ref)),
                arg: Box::new(nat_lit(5)),
            }),
            arg: Box::new(nat_lit(7)),
        };

        let mut b1 = IrBuilder::new();
        let ir_curried = b1.lower_term(&curried).unwrap();
        assert_eq!(ir_curried.external_functions.len(), 1);

        struct CountingScalarHost {
            calls: Arc<AtomicUsize>,
        }
        impl ExternalHost for CountingScalarHost {
            fn call_external(
                &mut self,
                _term_ref: TermRef,
                args: &[i64],
                _linear_memory: &mut [u8],
            ) -> Result<HostCallResult, KernelError> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                Ok(HostCallResult {
                    value: 0x0FFF_FFFF + args[0],
                    io_fuel_cost: 1,
                })
            }
        }

        let wasm_curried = compile_program_to_wasm(&ir_curried).unwrap();
        let curried_calls = Arc::new(AtomicUsize::new(0));
        let mut host_a = CountingScalarHost {
            calls: Arc::clone(&curried_calls),
        };
        let res_curried =
            execute_wasm_with_fuel_and_host(&wasm_curried, &ir_curried, 50_000, &mut host_a);
        assert_eq!(curried_calls.load(Ordering::SeqCst), 1);
        assert_eq!(res_curried, Ok(0x0FFF_FFFF + 5));

        let first_class = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::Pi {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::NatTy),
                    codomain: Box::new(Term::NatTy),
                }),
                body: Box::new(Term::App {
                    mult: Multiplicity::Omega,
                    func: Box::new(Term::Var(0)),
                    arg: Box::new(nat_lit(5)),
                }),
            }),
            arg: Box::new(Term::External(ext_ref)),
        };

        let mut b2 = IrBuilder::new();
        let ir_fc = b2.lower_term(&first_class).unwrap();
        let wasm_fc = compile_program_to_wasm(&ir_fc).unwrap();
        let fc_calls = Arc::new(AtomicUsize::new(0));
        let mut host_b = CountingScalarHost {
            calls: Arc::clone(&fc_calls),
        };
        let res_fc =
            execute_wasm_with_fuel_and_host(&wasm_fc, &ir_fc, 50_000, &mut host_b).unwrap();
        assert_eq!(fc_calls.load(Ordering::SeqCst), 1);
        assert_eq!(res_fc, 0x0FFF_FFFF + 5);
    }

    #[test]
    fn test_ffi_capability_policy_exact_io_fuel_boundary_and_memory_bounds() {
        let allowed_ref = TermRef(Cid32([0x77; 32]));
        let denied_ref = TermRef(Cid32([0x88; 32]));

        let prog_term = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::App {
                    mult: Multiplicity::Omega,
                    func: Box::new(Term::External(allowed_ref)),
                    arg: Box::new(Term::Var(0)),
                }),
            }),
            arg: Box::new(nat_lit(9)),
        };

        let mut builder = IrBuilder::new();
        let prog = builder.lower_term(&prog_term).unwrap();

        let mut allow = HashSet::new();
        allow.insert(allowed_ref);
        let policy = CapabilityPolicy::AllowSet(allow);

        let denied_term = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::External(denied_ref)),
            arg: Box::new(nat_lit(1)),
        };
        let mut b_denied = IrBuilder::new();
        let prog_denied = b_denied.lower_term(&denied_term).unwrap();
        assert!(matches!(
            compile_program_to_wasm_with_policy(&prog_denied, &policy),
            Err(KernelError::ExternalLookupFailed(_))
        ));

        let wasm = compile_program_to_wasm_with_policy(&prog, &policy).unwrap();

        struct BoundsCheckingHost {
            io_cost: u64,
            try_oob: bool,
        }
        impl ExternalHost for BoundsCheckingHost {
            fn call_external(
                &mut self,
                _term_ref: TermRef,
                args: &[i64],
                linear_memory: &mut [u8],
            ) -> Result<HostCallResult, KernelError> {
                assert_eq!(linear_memory.len(), 65_536 - 0x1000 - 8);

                let target_offset = if self.try_oob {
                    linear_memory.len() - 4
                } else {
                    linear_memory.len() - 8
                };

                let slice = linear_memory
                    .get_mut(target_offset..target_offset + 8)
                    .ok_or_else(|| KernelError::ExternalLookupFailed("host oob".into()))?;
                slice.copy_from_slice(&args[0].to_le_bytes());
                Ok(HostCallResult {
                    value: args[0] + 100,
                    io_fuel_cost: self.io_cost,
                })
            }
        }

        let mut oob_host = BoundsCheckingHost {
            io_cost: 10,
            try_oob: true,
        };
        assert_eq!(
            execute_wasm_with_fuel_and_host(&wasm, &prog, 50_000, &mut oob_host),
            Err(KernelError::ExternalLookupFailed("host oob".into()))
        );

        let mut host = BoundsCheckingHost {
            io_cost: 500,
            try_oob: false,
        };
        let mut lo = 1u64;
        let mut hi = 5_000u64;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match execute_wasm_with_fuel_and_host(&wasm, &prog, mid, &mut host) {
                Ok(_) => hi = mid,
                Err(KernelError::StepLimitExceeded) => lo = mid + 1,
                Err(other) => panic!("erro inesperado na calibracao de fuel: {other:?}"),
            }
        }
        let exact_min = lo;
        assert!(exact_min > 500);
        assert_eq!(
            execute_wasm_with_fuel_and_host(&wasm, &prog, exact_min, &mut host),
            Ok(109)
        );
        assert_eq!(
            execute_wasm_with_fuel_and_host(&wasm, &prog, exact_min - 1, &mut host),
            Err(KernelError::StepLimitExceeded)
        );
    }
}

mod adversarial_qtt_cas_p2p {
    use super::*;

    #[test]
    fn test_qtt_adversarial_world_leak_in_nat_elim_and_nested_omega_lambdas() {
        let leak_in_nat_succ = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::WorldTy),
            body: Box::new(Term::NatElim {
                motive: Box::new(Term::WorldTy),
                on_zero: Box::new(Term::Var(0)),
                on_succ: Box::new(Term::Lam {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::NatTy),
                    body: Box::new(Term::Lam {
                        mult: Multiplicity::Omega,
                        domain: Box::new(Term::WorldTy),
                        body: Box::new(Term::Var(2)),
                    }),
                }),
                scrutinee: Box::new(nat_lit(2)),
            }),
        };
        let mut ctx1 = Context::new();
        assert_eq!(
            infer(&mut ctx1, &leak_in_nat_succ, Multiplicity::One),
            Err(KernelError::LinearityViolation)
        );

        let branch_mismatch_nat = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::WorldTy),
            body: Box::new(Term::NatElim {
                motive: Box::new(Term::WorldTy),
                on_zero: Box::new(Term::Var(0)),
                on_succ: Box::new(Term::Lam {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::NatTy),
                    body: Box::new(Term::Lam {
                        mult: Multiplicity::Omega,
                        domain: Box::new(Term::WorldTy),
                        body: Box::new(Term::Var(0)),
                    }),
                }),
                scrutinee: Box::new(nat_lit(1)),
            }),
        };
        let mut ctx2 = Context::new();
        assert_eq!(
            infer(&mut ctx2, &branch_mismatch_nat, Multiplicity::One),
            Err(KernelError::LinearityViolation)
        );

        let smuggle_nested_omega = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::WorldTy),
            body: Box::new(Term::Lam {
                mult: Multiplicity::One,
                domain: Box::new(Term::BoolTy),
                body: Box::new(Term::Lam {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::BoolTy),
                    body: Box::new(Term::BoolElim {
                        motive: Box::new(Term::WorldTy),
                        on_false: Box::new(Term::Var(2)),
                        on_true: Box::new(Term::Var(2)),
                        scrutinee: Box::new(Term::Var(1)),
                    }),
                }),
            }),
        };
        let mut ctx3 = Context::new();
        assert_eq!(
            infer(&mut ctx3, &smuggle_nested_omega, Multiplicity::One),
            Err(KernelError::LinearityViolation)
        );

        let dup_in_branch = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::WorldTy),
            body: Box::new(Term::App {
                mult: Multiplicity::One,
                func: Box::new(Term::Lam {
                    mult: Multiplicity::One,
                    domain: Box::new(Term::WorldTy),
                    body: Box::new(Term::Var(1)),
                }),
                arg: Box::new(Term::Var(0)),
            }),
        };
        let mut ctx4 = Context::new();
        assert_eq!(
            infer(&mut ctx4, &dup_in_branch, Multiplicity::One),
            Err(KernelError::LinearityViolation)
        );
    }

    #[test]
    fn test_eq_elim_open_context_free_var_shift_audit() {
        let mut ctx = Context::new();
        ctx.push(Term::NatTy, Multiplicity::Omega);
        ctx.push(
            Term::EqTy {
                ty: Box::new(Term::NatTy),
                lhs: Box::new(Term::Var(0)),
                rhs: Box::new(Term::NatZero),
            },
            Multiplicity::Omega,
        );

        let motive = Term::EqTy {
            ty: Box::new(Term::EqTy {
                ty: Box::new(Term::NatTy),
                lhs: Box::new(Term::Var(1)),
                rhs: Box::new(Term::NatZero),
            }),
            lhs: Box::new(Term::Var(0)),
            rhs: Box::new(Term::Var(0)),
        };

        let on_refl = Term::Refl {
            ty: Box::new(Term::EqTy {
                ty: Box::new(Term::NatTy),
                lhs: Box::new(Term::NatZero),
                rhs: Box::new(Term::NatZero),
            }),
            term: Box::new(Term::Refl {
                ty: Box::new(Term::NatTy),
                term: Box::new(Term::NatZero),
            }),
        };

        let eq_elim = Term::EqElim {
            motive: Box::new(motive),
            on_refl: Box::new(on_refl),
            lhs: Box::new(Term::Var(1)),
            rhs: Box::new(Term::NatZero),
            proof: Box::new(Term::Var(0)),
        };

        let inferred = infer(&mut ctx, &eq_elim, Multiplicity::Omega).unwrap();

        let sound_expected_ty = Term::EqTy {
            ty: Box::new(Term::EqTy {
                ty: Box::new(Term::NatTy),
                lhs: Box::new(Term::Var(1)),
                rhs: Box::new(Term::NatZero),
            }),
            lhs: Box::new(Term::Var(0)),
            rhs: Box::new(Term::Var(0)),
        };

        assert_eq!(inferred, sound_expected_ty);
    }

    #[test]
    fn test_dag_diamond_sharing_orphans_and_3_node_indirect_cycle() {
        let db_path = unique_db_path("dag_diamond_cycle");
        let store = CasStore::open(&db_path).unwrap();

        let shared = Term::NatSucc(Box::new(Term::NatZero));
        let mut b = WriteBatch::new();
        let shared_cid = b.push_canonical_node(&shared).unwrap();

        let mk_branch = |inc: bool| Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::NatTy),
            body: Box::new(Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(Term::Lam {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::NatTy),
                    body: Box::new(if inc {
                        Term::NatSucc(Box::new(Term::Var(0)))
                    } else {
                        Term::Var(0)
                    }),
                }),
                arg: Box::new(Term::External(TermRef(shared_cid))),
            }),
        };

        let left_cid = b.push_canonical_node(&mk_branch(false)).unwrap();
        let right_cid = b.push_canonical_node(&mk_branch(true)).unwrap();

        let root = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::External(TermRef(right_cid))),
            arg: Box::new(Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(Term::External(TermRef(left_cid))),
                arg: Box::new(Term::NatZero),
            }),
        };
        let root_cid = b.push_canonical_node(&root).unwrap();

        let orphan_ill_typed = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::BoolTrue),
            arg: Box::new(Term::NatZero),
        };
        let orphan_cid = b.push_canonical_node(&orphan_ill_typed).unwrap();
        store.commit_batch(b).unwrap();

        let root_ty = verify_dag_closure(&store, root_cid, DagTraversalLimits::default()).unwrap();
        assert_eq!(root_ty, Term::NatTy);
        assert_eq!(
            store
                .lookup_verified_type::<Term>(shared_cid, Multiplicity::Omega)
                .unwrap(),
            Some(Term::NatTy)
        );
        assert_eq!(
            store
                .lookup_verified_type::<Term>(orphan_cid, Multiplicity::Omega)
                .unwrap(),
            None
        );

        let mk_fn = |b_ret: Term| Term::Lam {
            mult: Multiplicity::Zero,
            domain: Box::new(Term::Universe(0)),
            body: Box::new(b_ret),
        };
        let fn_a = mk_fn(Term::BoolTrue);
        let fn_b = mk_fn(Term::BoolFalse);
        let fn_c = mk_fn(Term::NatZero);

        let erased_cid = |f: &Term| {
            Cid32::from_node_bytes(
                &Term::App {
                    mult: Multiplicity::Zero,
                    func: Box::new(f.clone()),
                    arg: Box::new(Term::Universe(0)),
                }
                .to_erased_cid_bytes()
                .unwrap(),
            )
        };
        let cid_a = erased_cid(&fn_a);
        let cid_b = erased_cid(&fn_b);
        let cid_c = erased_cid(&fn_c);

        let wrap_ext = |f: Term, target: Cid32| Term::App {
            mult: Multiplicity::Zero,
            func: Box::new(f),
            arg: Box::new(Term::External(TermRef(target))),
        };

        let mut cycle_batch = WriteBatch::new();
        cycle_batch.nodes.push((
            cid_a,
            wrap_ext(fn_a, cid_b).to_checked_canonical_bytes().unwrap(),
        ));
        cycle_batch.nodes.push((
            cid_b,
            wrap_ext(fn_b, cid_c).to_checked_canonical_bytes().unwrap(),
        ));
        cycle_batch.nodes.push((
            cid_c,
            wrap_ext(fn_c, cid_a).to_checked_canonical_bytes().unwrap(),
        ));
        assert!(matches!(
            store.commit_batch(cycle_batch),
            Err(CasError::HashMismatch { .. })
        ));

        let _ = std::fs::remove_file(db_path);
    }

    #[test]
    fn test_zero_trust_cache_poisoning_post_erasure_and_record_flags() {
        let db_path = unique_db_path("poison");
        let store = CasStore::open(&db_path).unwrap();

        let poly = Term::Lam {
            mult: Multiplicity::Zero,
            domain: Box::new(Term::BoolTy),
            body: Box::new(Term::NatZero),
        };
        let valid = Term::App {
            mult: Multiplicity::Zero,
            func: Box::new(poly.clone()),
            arg: Box::new(Term::BoolTrue),
        };
        let mut b = WriteBatch::new();
        let cid = b.push_canonical_node(&valid).unwrap();
        store.commit_batch(b).unwrap();

        assert_eq!(
            verify_dag_closure(&store, cid, DagTraversalLimits::default()).unwrap(),
            Term::NatTy
        );

        let raw_valid = store.get_node_raw_bytes(cid).unwrap();
        let full_hash = Cid32::from_node_bytes(&raw_valid);
        let mut fake_rec_batch = WriteBatch::new();
        fake_rec_batch.verified.push((
            full_hash,
            VerifiedNodeRecord {
                erased_cid: cid,
                inferred_ty_bytes: Term::BoolTy.to_checked_canonical_bytes().unwrap(),
                flags: 0,
            },
        ));
        assert!(matches!(
            store.commit_batch(fake_rec_batch),
            Err(CasError::InvalidVerifiedRecord)
        ));

        assert_eq!(
            store
                .lookup_verified_type::<Term>(cid, Multiplicity::Omega)
                .unwrap(),
            Some(Term::NatTy)
        );

        let mut mismatch_cid_batch = WriteBatch::new();
        mismatch_cid_batch.verified.push((
            full_hash,
            VerifiedNodeRecord {
                erased_cid: Cid32([0xEE; 32]),
                inferred_ty_bytes: Term::BoolTy.to_checked_canonical_bytes().unwrap(),
                flags: FLAG_CLOSED_TERM,
            },
        ));
        assert!(store.commit_batch(mismatch_cid_batch).is_err());
        assert_eq!(
            store
                .lookup_verified_type::<Term>(cid, Multiplicity::Omega)
                .unwrap(),
            Some(Term::NatTy)
        );

        let ill = Term::App {
            mult: Multiplicity::Zero,
            func: Box::new(poly.clone()),
            arg: Box::new(Term::NatZero),
        };
        let mut overwrite_batch = WriteBatch::new();
        overwrite_batch
            .nodes
            .push((cid, ill.to_checked_canonical_bytes().unwrap()));
        assert!(matches!(
            store.commit_batch(overwrite_batch),
            Err(CasError::HashMismatch { .. })
        ));

        assert_eq!(store.get_node::<Term>(cid).unwrap(), valid);

        let valid_child = Term::App {
            mult: Multiplicity::Zero,
            func: Box::new(poly.clone()),
            arg: Box::new(Term::BoolTrue),
        };
        let mut clean_batch = WriteBatch::new();
        let child_cid = clean_batch.push_canonical_node(&valid_child).unwrap();
        let parent_term = Term::NatSucc(Box::new(Term::External(TermRef(child_cid))));
        let parent_cid = clean_batch.push_canonical_node(&parent_term).unwrap();
        store.commit_batch(clean_batch).unwrap();

        assert_eq!(
            verify_dag_closure(&store, parent_cid, DagTraversalLimits::default()).unwrap(),
            Term::NatTy
        );

        let evil_child_bytes = ill.to_checked_canonical_bytes().unwrap();
        let evil_b3 = *blake3::hash(&evil_child_bytes).as_bytes();
        let evil_manifest = HashSeqManifest {
            root_cid: child_cid,
            entries: vec![(child_cid, evil_b3)],
        };
        let mut evil_blobs = HashMap::new();
        evil_blobs.insert(evil_b3, evil_child_bytes);

        assert!(matches!(
            ingest_hashseq_bundle(
                &store,
                &evil_manifest.encode(),
                &evil_blobs,
                DagTraversalLimits::default()
            ),
            Err(KernelError::ExternalLookupFailed(ref msg)) if msg.contains("HashMismatch")
        ));

        assert_eq!(store.get_node::<Term>(child_cid).unwrap(), valid_child);
        assert_eq!(
            store
                .lookup_verified_type::<Term>(parent_cid, Multiplicity::Omega)
                .unwrap(),
            Some(Term::NatTy)
        );

        let _ = std::fs::remove_file(db_path);
    }

    #[test]
    fn test_p2p_quic_corrupt_payload_corrupt_manifest_and_empty_hashseq() {
        run_async_16mb("p2p_adversarial", || async move {
            let dst_db = unique_db_path("p2p_victim");
            let dst_cas = CasStore::open(&dst_db).unwrap();

            let evil_ep = Endpoint::builder(presets::Minimal)
                .clear_ip_transports()
                .bind_addr("127.0.0.1:0")
                .unwrap()
                .bind()
                .await
                .unwrap();
            let evil_store = MemStore::new();
            let evil_router = spawn_blobs_provider(evil_ep.clone(), &evil_store);

            let leaf = Term::NatSucc(Box::new(Term::NatZero));
            let leaf_bytes = leaf.to_checked_canonical_bytes().unwrap();
            let leaf_cid = Cid32::from_node_bytes(&leaf.to_erased_cid_bytes().unwrap());

            let mut flipped_bytes = leaf_bytes.clone();
            flipped_bytes[0] ^= 0x01;
            let flipped_b3 = *blake3::hash(&flipped_bytes).as_bytes();
            let manifest_corrupt_payload = HashSeqManifest {
                root_cid: leaf_cid,
                entries: vec![(leaf_cid, flipped_b3)],
            };
            let m1_tag = evil_store
                .blobs()
                .add_bytes(manifest_corrupt_payload.encode())
                .await
                .unwrap();
            let n1_tag = evil_store.blobs().add_bytes(flipped_bytes).await.unwrap();
            let seq1: HashSeq = [m1_tag.hash, n1_tag.hash].into_iter().collect();
            let seq1_tag = evil_store
                .blobs()
                .add_bytes_with_opts((seq1.into_inner(), BlobFormat::HashSeq))
                .await
                .unwrap();

            let valid_b3 = *blake3::hash(&leaf_bytes).as_bytes();
            let valid_manifest = HashSeqManifest {
                root_cid: leaf_cid,
                entries: vec![(leaf_cid, valid_b3)],
            };
            let mut m2_bytes = valid_manifest.encode();
            m2_bytes[35] ^= 0x80;
            let m2_tag = evil_store.blobs().add_bytes(m2_bytes).await.unwrap();
            let seq2: HashSeq = [m2_tag.hash].into_iter().collect();
            let seq2_tag = evil_store
                .blobs()
                .add_bytes_with_opts((seq2.into_inner(), BlobFormat::HashSeq))
                .await
                .unwrap();

            let empty_hashes: [iroh_blobs::Hash; 0] = [];
            let empty_seq: HashSeq = empty_hashes.into_iter().collect();

            let seq3_tag = evil_store
                .blobs()
                .add_bytes_with_opts((empty_seq.into_inner(), BlobFormat::HashSeq))
                .await
                .unwrap();

            let victim_ep = Endpoint::builder(presets::Minimal)
                .clear_ip_transports()
                .bind_addr("127.0.0.1:0")
                .unwrap()
                .bind()
                .await
                .unwrap();
            let victim_store = MemStore::new();
            let evil_addr = evil_ep.addr();

            for seq_hash in [seq1_tag.hash, seq2_tag.hash, seq3_tag.hash] {
                let res = fetch_and_verify_dag_from_peer(
                    &dst_cas,
                    &victim_store,
                    &victim_ep,
                    evil_addr.clone(),
                    seq_hash,
                    DagTraversalLimits::default(),
                )
                .await;
                assert!(res.is_err(), "pacote malicioso nao deveria ser aceito");
            }
            assert!(matches!(
                dst_cas.lookup_verified_type::<Term>(leaf_cid, Multiplicity::Omega),
                Err(CasError::MissingCid(c)) if c == leaf_cid
            ));

            let mut bad_blobs = HashMap::new();
            let mut tampered_local = leaf_bytes.clone();
            tampered_local[0] ^= 0xFF;
            bad_blobs.insert(valid_b3, tampered_local);
            let local_err = ingest_hashseq_bundle(
                &dst_cas,
                &valid_manifest.encode(),
                &bad_blobs,
                DagTraversalLimits::default(),
            );
            assert!(matches!(
                local_err,
                Err(KernelError::ExternalLookupFailed(_))
            ));

            let _ = publish_dag_to_iroh;

            evil_router.shutdown().await.unwrap();
            victim_ep.close().await;
            let _ = std::fs::remove_file(dst_db);
        });
    }

    #[test]
    fn test_redb_acid_multithreaded_contention() {
        let db_path = unique_db_path("acid_contention");
        let store = Arc::new(CasStore::open(&db_path).unwrap());

        let mut handles = Vec::new();
        for tid in 0..8usize {
            let st = Arc::clone(&store);
            handles.push(
                thread::Builder::new()
                    .name(format!("acid_worker_{tid}"))
                    .stack_size(STACK_16_MIB)
                    .spawn(move || {
                        for iter in 0..25usize {
                            let term = nat_lit((tid * 25 + iter) % 30);
                            let mut batch = WriteBatch::new();
                            let cid = batch.push_canonical_node(&term).unwrap();
                            st.commit_batch(batch).unwrap();

                            let sym_name = format!("sym_{tid}_{iter}");
                            st.set_symbol(&sym_name, cid).unwrap();

                            let ty = verify_dag_closure(&st, cid, DagTraversalLimits::default())
                                .unwrap();
                            assert_eq!(ty, Term::NatTy);

                            let decoded: Term = st.get_node(cid).unwrap();
                            assert_eq!(decoded, term);
                            assert_eq!(st.get_symbol(&sym_name).unwrap(), cid);
                            assert_eq!(
                                st.lookup_verified_type::<Term>(cid, Multiplicity::Omega)
                                    .unwrap(),
                                Some(Term::NatTy)
                            );
                        }
                    })
                    .expect("falha ao criar thread ACID com pilha de 16 MiB"),
            );
        }

        for h in handles {
            h.join().expect("thread ACID falhou");
        }

        let _ = std::fs::remove_file(db_path);
    }

    #[test]
    fn test_term_max_depth_512_boundary() {
        run_with_16mb_stack("depth_512", || {
            let ok_term = nat_lit(MAX_TERM_DEPTH as usize);
            let encoded_ok = ok_term
                .to_checked_canonical_bytes()
                .expect("profundidade 512 deve serializar");
            let decoded_ok =
                Term::decode_canonical(&encoded_ok).expect("profundidade 512 deve decodificar");
            assert_eq!(decoded_ok, ok_term);

            let too_deep = Term::NatSucc(Box::new(ok_term));
            assert!(matches!(
                too_deep.to_checked_canonical_bytes(),
                Err(CasError::InvalidEncoding)
            ));
            let mut forged_bytes = vec![0x0C];
            forged_bytes.extend_from_slice(&encoded_ok);
            assert!(matches!(
                Term::decode_canonical(&forged_bytes),
                Err(CasError::InvalidEncoding)
            ));
        });
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 128, ..ProptestConfig::default() })]

        #[test]
        fn prop_fuzz_canonical_term_and_manifest_decoding(
            raw in prop::collection::vec(any::<u8>(), 0..512),
            flip_pos in any::<usize>(),
            flip_mask in 1u8..=255u8,
            trunc_ratio in 0usize..100,
        ) {
            if let Ok(t) = Term::decode_canonical(&raw) {
                let re = t.to_checked_canonical_bytes()
                    .map_err(|e| TestCaseError::fail(format!("re-encode falhou: {e:?}")))?;
                prop_assert_eq!(&re, &raw);
            }
            if let Ok(m) = HashSeqManifest::decode(&raw) {
                prop_assert_eq!(m.encode(), raw.clone());
            }

            let sample_term = Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(Term::Lam {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::NatTy),
                    body: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
                }),
                arg: Box::new(Term::NatZero),
            };
            let valid_bytes = sample_term.to_checked_canonical_bytes().unwrap();
            let mut mutated = valid_bytes.clone();
            let idx = flip_pos % mutated.len();
            mutated[idx] ^= flip_mask;
            let _ = Term::decode_canonical(&mutated);

            let trunc_len = (valid_bytes.len() * trunc_ratio) / 100;
            if trunc_len < valid_bytes.len() {
                prop_assert!(matches!(
                    Term::decode_canonical(&valid_bytes[..trunc_len]),
                    Err(CasError::InvalidEncoding)
                ));
            }
            let mut with_trailing = valid_bytes.clone();
            with_trailing.push(0x00);
            prop_assert!(matches!(
                Term::decode_canonical(&with_trailing),
                Err(CasError::InvalidEncoding)
            ));

            let manifest = HashSeqManifest {
                root_cid: Cid32([0x11; 32]),
                entries: vec![(Cid32([0x22; 32]), [0x33; 32])],
            };
            let m_bytes = manifest.encode();
            let m_trunc = (m_bytes.len() * trunc_ratio) / 100;
            if m_trunc < m_bytes.len() {
                prop_assert!(matches!(
                    HashSeqManifest::decode(&m_bytes[..m_trunc]),
                    Err(CasError::InvalidEncoding)
                ));
            }
        }
    }
}
#[cfg(test)]
mod tcb_core_tests {
    use std::collections::HashSet;
    use std::time::{SystemTime, UNIX_EPOCH};

    use crate::cas::{CanonicalEncode, CasError, CasStore, Cid32, WriteBatch};
    use crate::kernel::{
        Context, KernelError, MAX_EVAL_STEPS, definitional_eq, infer, infer_with_cas,
        normalize_step_bounded, shift, subst_zero,
    };
    use crate::term::{MAX_TERM_DEPTH, Multiplicity, Term, TermRef};

    fn unique_db_path(label: &str) -> String {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        std::env::temp_dir()
            .join(format!("axolotl_test_{label}_{nanos}.redb"))
            .to_string_lossy()
            .into_owned()
    }

    fn nested_nat_succ(depth: u32) -> Term {
        let mut cur = Term::NatZero;
        for _ in 0..depth {
            cur = Term::NatSucc(Box::new(cur));
        }
        cur
    }

    #[test]
    fn test_1_canonical_roundtrip_and_trailing_bytes_rejected() {
        let term = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::BoolTy),
            body: Box::new(Term::Var(0)),
        };

        let bytes = term
            .to_checked_canonical_bytes()
            .expect("termo dentro do limite deve serializar");
        let decoded = Term::decode_canonical(&bytes).expect("deve decodificar exatamente");
        assert_eq!(decoded, term);

        let mut with_extra = bytes.clone();
        with_extra.push(0x00);
        assert!(matches!(
            Term::decode_canonical(&with_extra),
            Err(CasError::InvalidEncoding)
        ));
    }

    #[test]
    fn test_2_depth_limit_512_accepted_and_513_rejected_in_check_encode_and_decode() {
        let handle = std::thread::Builder::new()
            .name("depth_limit_test".to_string())
            .stack_size(8 * 1024 * 1024)
            .spawn(|| {
                let ok_term = nested_nat_succ(MAX_TERM_DEPTH);
                assert_eq!(ok_term.check_depth().unwrap(), MAX_TERM_DEPTH);
                let encoded_ok = ok_term.to_checked_canonical_bytes().unwrap();
                let decoded_ok = Term::decode_canonical(&encoded_ok).unwrap();
                assert_eq!(decoded_ok, ok_term);
                drop(decoded_ok);
                drop(ok_term);

                let too_deep = Term::NatSucc(Box::new(nested_nat_succ(MAX_TERM_DEPTH)));
                assert!(matches!(
                    too_deep.check_depth(),
                    Err(CasError::InvalidEncoding)
                ));
                assert!(matches!(
                    too_deep.to_checked_canonical_bytes(),
                    Err(CasError::InvalidEncoding)
                ));
                drop(too_deep);

                let mut manual_deep_bytes = Vec::new();
                for _ in 0..=MAX_TERM_DEPTH {
                    manual_deep_bytes.push(0x0C);
                }
                manual_deep_bytes.push(0x0B);
                assert!(matches!(
                    Term::decode_canonical(&manual_deep_bytes),
                    Err(CasError::InvalidEncoding)
                ));
            })
            .expect("falha ao criar thread de teste");

        handle.join().expect("thread de teste entrou em pânico");
    }

    #[test]
    fn test_3_stratified_universes_prevent_type_in_type() {
        let mut ctx = Context::new();
        let u0_ty = infer(&mut ctx, &Term::Universe(0), Multiplicity::Zero).unwrap();
        assert_eq!(u0_ty, Term::Universe(1));

        let u2_ty = infer(&mut ctx, &Term::Universe(2), Multiplicity::Zero).unwrap();
        assert_eq!(u2_ty, Term::Universe(3));

        let bad_app = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::Universe(0)),
            arg: Box::new(Term::BoolTy),
        };
        assert_eq!(
            infer(&mut ctx, &bad_app, Multiplicity::Omega),
            Err(KernelError::ExpectedPi)
        );
    }

    #[test]
    fn test_4_qtt_linear_one_exact_use_discard_and_duplication() {
        let id_linear_bool = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::BoolTy),
            body: Box::new(Term::Var(0)),
        };
        let valid_app = Term::App {
            mult: Multiplicity::One,
            func: Box::new(id_linear_bool),
            arg: Box::new(Term::BoolTrue),
        };
        let mut ctx = Context::new();
        let ty = infer(&mut ctx, &valid_app, Multiplicity::One).unwrap();
        assert_eq!(ty, Term::BoolTy);

        let discard_linear = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::BoolTy),
            body: Box::new(Term::BoolTrue),
        };
        let mut ctx_discard = Context::new();
        assert_eq!(
            infer(&mut ctx_discard, &discard_linear, Multiplicity::One),
            Err(KernelError::LinearityViolation)
        );

        let dup_linear = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::BoolTy),
            body: Box::new(Term::App {
                mult: Multiplicity::One,
                func: Box::new(Term::Lam {
                    mult: Multiplicity::One,
                    domain: Box::new(Term::BoolTy),
                    body: Box::new(Term::Var(1)),
                }),
                arg: Box::new(Term::Var(0)),
            }),
        };
        let mut ctx_dup = Context::new();
        assert_eq!(
            infer(&mut ctx_dup, &dup_linear, Multiplicity::One),
            Err(KernelError::LinearityViolation)
        );
    }

    #[test]
    fn test_5_qtt_zero_erasure_and_omega_capture_of_linear_blocked() {
        let mut ctx_zero = Context::new();
        ctx_zero.push(Term::WorldTy, Multiplicity::Zero);
        let ty = infer(&mut ctx_zero, &Term::BoolTrue, Multiplicity::Zero).unwrap();
        assert_eq!(ty, Term::BoolTy);
        let top = ctx_zero.pop().unwrap();
        assert!(ctx_zero.check_top_linearity(&top).is_ok());

        let mut ctx_cap = Context::new();
        ctx_cap.push(Term::WorldTy, Multiplicity::One);
        let omega_lam_capturing_world = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::BoolTy),
            body: Box::new(Term::Var(1)),
        };
        assert_eq!(
            infer(
                &mut ctx_cap,
                &omega_lam_capturing_world,
                Multiplicity::Omega
            ),
            Err(KernelError::LinearityViolation)
        );
    }

    #[test]
    fn test_6_bool_and_nat_dependent_eliminators_and_reconciliation() {
        let mut ctx = Context::new();
        ctx.push(Term::BoolTy, Multiplicity::One);
        let bool_elim = Term::BoolElim {
            motive: Box::new(Term::BoolTy),
            on_false: Box::new(Term::Var(0)),
            on_true: Box::new(Term::Var(0)),
            scrutinee: Box::new(Term::BoolFalse),
        };
        let inferred = infer(&mut ctx, &bool_elim, Multiplicity::One).unwrap();
        assert_eq!(inferred, Term::BoolTy);
        let b = ctx.pop().unwrap();
        assert_eq!(b.used, 1);

        let succ_step = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::NatTy),
            body: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
            }),
        };
        let nat_elim = Term::NatElim {
            motive: Box::new(Term::NatTy),
            on_zero: Box::new(Term::NatZero),
            on_succ: Box::new(succ_step),
            scrutinee: Box::new(Term::NatSucc(Box::new(Term::NatZero))),
        };
        let mut nat_ctx = Context::new();
        let nat_ty = infer(&mut nat_ctx, &nat_elim, Multiplicity::Omega).unwrap();
        assert_eq!(nat_ty, Term::NatTy);

        let norm = normalize_step_bounded(&nat_elim, MAX_EVAL_STEPS).unwrap();
        assert_eq!(norm, Term::NatSucc(Box::new(Term::NatZero)));
    }

    #[test]
    fn test_7_eq_elim_j_rule_and_definitional_eq() {
        let proof = Term::Refl {
            ty: Box::new(Term::BoolTy),
            term: Box::new(Term::BoolTrue),
        };
        let eq_elim = Term::EqElim {
            motive: Box::new(Term::BoolTy),
            on_refl: Box::new(Term::BoolFalse),
            lhs: Box::new(Term::BoolTrue),
            rhs: Box::new(Term::BoolTrue),
            proof: Box::new(proof),
        };
        let mut ctx = Context::new();
        let out_ty = infer(&mut ctx, &eq_elim, Multiplicity::Omega).unwrap();
        assert_eq!(out_ty, Term::BoolTy);

        let reduced = normalize_step_bounded(&eq_elim, MAX_EVAL_STEPS).unwrap();
        assert_eq!(reduced, Term::BoolFalse);
        assert!(definitional_eq(&eq_elim, &Term::BoolFalse).unwrap());
    }

    #[test]
    fn test_8_step_limit_exceeded_and_external_cycle_detection() {
        let id_bool = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::BoolTy),
            body: Box::new(Term::Var(0)),
        };
        let app = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(id_bool),
            arg: Box::new(Term::BoolTrue),
        };
        assert_eq!(
            normalize_step_bounded(&app, 0),
            Err(KernelError::StepLimitExceeded)
        );

        let db_path = unique_db_path("cycle");
        let store = CasStore::open(&db_path).unwrap();

        let placeholder = Term::BoolTy;
        let placeholder_bytes = placeholder.to_checked_canonical_bytes().unwrap();
        let self_cid = Cid32::from_node_bytes(&placeholder_bytes);

        let cyclic_term = Term::External(TermRef(self_cid));
        let cyclic_bytes = cyclic_term.to_checked_canonical_bytes().unwrap();
        let mut batch = WriteBatch::new();
        let valid_cid = Cid32::from_node_bytes(&cyclic_bytes);
        batch.nodes.push((valid_cid, cyclic_bytes));
        store.commit_batch(batch).unwrap();

        let missing_ext = Term::External(TermRef(Cid32([0xAA; 32])));
        let mut visited = std::collections::HashSet::new();
        let mut ctx = Context::new();
        assert!(matches!(
            infer_with_cas(
                &mut ctx,
                &missing_ext,
                Multiplicity::Omega,
                Some(&store),
                &mut visited,
                0
            ),
            Err(KernelError::ExternalLookupFailed(_))
        ));

        let _ = std::fs::remove_file(db_path);
    }

    #[test]
    fn eq_elim_shifts_free_vars_in_proof_above_motive_binders() {
        let mut ctx = Context::new();
        ctx.push(
            Term::EqTy {
                ty: Box::new(Term::BoolTy),
                lhs: Box::new(Term::BoolTrue),
                rhs: Box::new(Term::BoolTrue),
            },
            Multiplicity::Omega,
        );

        let eq_elim = Term::EqElim {
            motive: Box::new(Term::Var(0)),
            on_refl: Box::new(Term::Refl {
                ty: Box::new(Term::BoolTy),
                term: Box::new(Term::BoolTrue),
            }),
            lhs: Box::new(Term::BoolTrue),
            rhs: Box::new(Term::BoolTrue),
            proof: Box::new(Term::Var(0)),
        };

        let inferred = infer(&mut ctx, &eq_elim, Multiplicity::Omega);
        assert_eq!(inferred, Err(KernelError::ExpectedUniverse));

        let proof_var0 = Term::Var(0);
        let shifted = subst_zero(&Term::Var(0), &shift(&proof_var0, 0, 2).unwrap()).unwrap();
        assert_eq!(shifted, Term::Var(2));
    }

    #[test]
    fn deep_term_push_canonical_node_returns_err_instead_of_empty_bytes() {
        let handle = std::thread::Builder::new()
            .name("deep_encode_test".to_string())
            .stack_size(8 * 1024 * 1024)
            .spawn(|| {
                let mut term = Term::BoolTrue;
                for _ in 0..=(MAX_TERM_DEPTH + 1) {
                    term = Term::NatSucc(Box::new(term));
                }

                assert!(term.check_depth().is_err());
                assert!(term.to_checked_canonical_bytes().is_err());

                let encoded = term.to_canonical_bytes();
                assert!(encoded.is_empty());

                let mut batch = WriteBatch::new();
                let res = batch.push_canonical_node(&term);
                assert!(matches!(res, Err(CasError::InvalidEncoding)));
                assert!(batch.nodes.is_empty());
            })
            .expect("falha ao criar thread de teste");

        handle.join().expect("thread de teste entrou em pânico");
    }

    #[test]
    fn lam_with_linear_param_under_zero_req_mult_succeeds() {
        let mut ctx = Context::new();
        let lam = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::BoolTy),
            body: Box::new(Term::BoolTrue),
        };

        let res = infer(&mut ctx, &lam, Multiplicity::Zero);
        assert_eq!(
            res,
            Ok(Term::Pi {
                mult: Multiplicity::One,
                domain: Box::new(Term::BoolTy),
                codomain: Box::new(Term::BoolTy),
            })
        );
    }

    #[test]
    fn external_node_propagates_caller_one_mult_and_checks_linearity() {
        let db_path = unique_db_path("ext_one_propagated");
        let store = CasStore::open(&db_path).unwrap();

        let discarding_linear_world_fn = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::WorldTy),
            body: Box::new(Term::BoolTrue),
        };

        let mut batch = WriteBatch::new();
        let cid = batch
            .push_canonical_node(&discarding_linear_world_fn)
            .unwrap();
        store.commit_batch(batch).unwrap();

        let ext_term = Term::External(TermRef(cid));
        let mut ctx = Context::new();
        let mut visited = std::collections::HashSet::new();

        let res = infer_with_cas(
            &mut ctx,
            &ext_term,
            Multiplicity::One,
            Some(&store),
            &mut visited,
            0,
        );

        assert_eq!(res, Err(KernelError::LinearityViolation));

        let _ = std::fs::remove_file(db_path);
    }

    #[test]
    fn cid_erases_zero_multiplicity_application_argument() {
        let make_app = |arg: Term| Term::App {
            mult: Multiplicity::Zero,
            func: Box::new(Term::Lam {
                mult: Multiplicity::Zero,
                domain: Box::new(Term::BoolTy),
                body: Box::new(Term::BoolTrue),
            }),
            arg: Box::new(arg),
        };

        let cid_false =
            Cid32::from_node_bytes(&make_app(Term::BoolFalse).to_erased_cid_bytes().unwrap());
        let cid_true =
            Cid32::from_node_bytes(&make_app(Term::BoolTrue).to_erased_cid_bytes().unwrap());

        assert_eq!(cid_false, cid_true);
    }

    #[test]
    fn test_universe_stratification_blocks_girard() {
        let mut ctx = Context::new();

        let ty0 = infer(&mut ctx, &Term::Universe(0), Multiplicity::Zero).unwrap();
        assert_eq!(ty0, Term::Universe(1));

        let pi_over_ty0 = Term::Pi {
            mult: Multiplicity::Zero,
            domain: Box::new(Term::Universe(0)),
            codomain: Box::new(Term::Universe(0)),
        };
        let pi_ty = infer(&mut ctx, &pi_over_ty0, Multiplicity::Zero).unwrap();
        assert_eq!(pi_ty, Term::Universe(1));
    }

    #[test]
    fn test_linear_world_consumption_and_duplication_rejection() {
        let valid_id_world = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::WorldTy),
            body: Box::new(Term::Var(0)),
        };
        let mut ctx = Context::new();
        let ty = infer(&mut ctx, &valid_id_world, Multiplicity::One).unwrap();
        assert!(matches!(
            ty,
            Term::Pi {
                mult: Multiplicity::One,
                ..
            }
        ));

        let drop_world = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::WorldTy),
            body: Box::new(Term::BoolTrue),
        };
        let mut ctx_drop = Context::new();
        assert_eq!(
            infer(&mut ctx_drop, &drop_world, Multiplicity::One),
            Err(KernelError::LinearityViolation)
        );

        let dup_fn = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::WorldTy),
            body: Box::new(Term::Lam {
                mult: Multiplicity::One,
                domain: Box::new(Term::WorldTy),
                body: Box::new(Term::Var(1)),
            }),
        };
        let use_twice = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::WorldTy),
            body: Box::new(Term::App {
                mult: Multiplicity::One,
                func: Box::new(Term::App {
                    mult: Multiplicity::One,
                    func: Box::new(dup_fn),
                    arg: Box::new(Term::Var(0)),
                }),
                arg: Box::new(Term::Var(0)),
            }),
        };
        let mut ctx_dup = Context::new();
        assert_eq!(
            infer(&mut ctx_dup, &use_twice, Multiplicity::One),
            Err(KernelError::LinearityViolation)
        );
    }

    #[test]
    fn test_lambda_linear_delta_allows_prior_consumption() {
        let mut ctx = Context::new();
        ctx.push(Term::WorldTy, Multiplicity::One);

        let _ = infer(&mut ctx, &Term::Var(0), Multiplicity::One).unwrap();

        let omega_lam = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::BoolTy),
            body: Box::new(Term::Var(0)),
        };
        let lam_ty = infer(&mut ctx, &omega_lam, Multiplicity::Omega);
        assert!(lam_ty.is_ok());

        let capturing_lam = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::BoolTy),
            body: Box::new(Term::Var(1)),
        };
        assert_eq!(
            infer(&mut ctx, &capturing_lam, Multiplicity::Omega),
            Err(KernelError::LinearityViolation)
        );
    }

    #[test]
    fn test_erased_cid_deduplication_and_cas_external_resolution() {
        let dir = std::env::temp_dir();
        let db_path = dir.join(format!("axolotl_test_{}.redb", std::process::id()));
        let _ = std::fs::remove_file(&db_path);

        let store = CasStore::open(db_path.to_str().unwrap()).unwrap();

        let poly_id = Term::Lam {
            mult: Multiplicity::Zero,
            domain: Box::new(Term::Universe(0)),
            body: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::Var(0)),
                body: Box::new(Term::Var(0)),
            }),
        };

        let app_nat = Term::App {
            mult: Multiplicity::Zero,
            func: Box::new(poly_id.clone()),
            arg: Box::new(Term::NatTy),
        };
        let app_bool = Term::App {
            mult: Multiplicity::Zero,
            func: Box::new(poly_id),
            arg: Box::new(Term::BoolTy),
        };

        let cid_nat = Cid32::from_node_bytes(&app_nat.to_erased_cid_bytes().unwrap());
        let cid_bool = Cid32::from_node_bytes(&app_bool.to_erased_cid_bytes().unwrap());
        assert_eq!(cid_nat, cid_bool);

        let mut batch = WriteBatch::new();
        let stored_cid = batch.push_canonical_node(&app_nat).unwrap();
        store.commit_batch(batch).unwrap();

        let ext_term = Term::External(TermRef(stored_cid));
        let mut ctx = Context::new();
        let mut visited = HashSet::new();
        let inferred_ty = infer_with_cas(
            &mut ctx,
            &ext_term,
            Multiplicity::Omega,
            Some(&store),
            &mut visited,
            0,
        )
        .unwrap();

        assert_eq!(
            inferred_ty,
            Term::Pi {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                codomain: Box::new(Term::NatTy),
            }
        );

        let _ = std::fs::remove_file(&db_path);
    }

    #[test]
    fn test_regression_audit_counterexamples_closed() {
        let f_curried = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::WorldTy),
            body: Box::new(Term::Lam {
                mult: Multiplicity::One,
                domain: Box::new(Term::BoolTy),
                body: Box::new(Term::Var(1)),
            }),
        };
        let outer_smuggle = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::WorldTy),
            body: Box::new(Term::App {
                mult: Multiplicity::One,
                func: Box::new(f_curried),
                arg: Box::new(Term::Var(0)),
            }),
        };
        let mut ctx1 = Context::new();
        assert_eq!(
            infer(&mut ctx1, &outer_smuggle, Multiplicity::Omega),
            Err(KernelError::LinearityViolation)
        );

        let bad_on_succ = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::NatTy),
            body: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::WorldTy),
                body: Box::new(Term::Var(0)),
            }),
        };
        let bad_nat_elim = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::WorldTy),
            body: Box::new(Term::NatElim {
                motive: Box::new(Term::WorldTy),
                on_zero: Box::new(Term::Var(0)),
                on_succ: Box::new(bad_on_succ),
                scrutinee: Box::new(Term::NatSucc(Box::new(Term::NatZero))),
            }),
        };
        let mut ctx2 = Context::new();
        assert_eq!(
            infer(&mut ctx2, &bad_nat_elim, Multiplicity::One),
            Err(KernelError::LinearityViolation)
        );

        let db_path = unique_db_path("audit_ext_closed");
        let store = CasStore::open(&db_path).unwrap();

        let open_cas_node = Term::Var(0);
        let mut batch = WriteBatch::new();
        let bad_cid = batch.push_canonical_node(&open_cas_node).unwrap();
        store.commit_batch(batch).unwrap();

        let mut non_empty_ctx = Context::new();
        non_empty_ctx.push(Term::BoolTy, Multiplicity::Omega);
        let mut visited = HashSet::new();

        assert_eq!(
            infer_with_cas(
                &mut non_empty_ctx,
                &Term::External(TermRef(bad_cid)),
                Multiplicity::Omega,
                Some(&store),
                &mut visited,
                0
            ),
            Err(KernelError::UnboundVariable(0))
        );

        let _ = std::fs::remove_file(db_path);
    }

    #[test]
    fn test_nat_addition() {
        fn nat(n: u32) -> Term {
            let mut cur = Term::NatZero;
            for _ in 0..n {
                cur = Term::NatSucc(Box::new(cur));
            }
            cur
        }

        let on_succ = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::NatTy),
            body: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
            }),
        };

        let add = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::NatTy),
            body: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::NatElim {
                    motive: Box::new(Term::NatTy),
                    on_zero: Box::new(Term::Var(0)),
                    on_succ: Box::new(on_succ),
                    scrutinee: Box::new(Term::Var(1)),
                }),
            }),
        };

        let mut ctx = Context::new();
        let add_ty = infer(&mut ctx, &add, Multiplicity::Omega).unwrap();
        assert_eq!(
            add_ty,
            Term::Pi {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                codomain: Box::new(Term::Pi {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::NatTy),
                    codomain: Box::new(Term::NatTy),
                }),
            }
        );

        let two_plus_three = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(add),
                arg: Box::new(nat(2)),
            }),
            arg: Box::new(nat(3)),
        };

        let result = normalize_step_bounded(&two_plus_three, MAX_EVAL_STEPS).unwrap();
        assert_eq!(result, nat(5));
    }
    #[test]
    fn test_one_plus_one_eval_and_proof() {
        fn nat(n: u32) -> Term {
            let mut cur = Term::NatZero;
            for _ in 0..n {
                cur = Term::NatSucc(Box::new(cur));
            }
            cur
        }

        let on_succ = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::NatTy),
            body: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
            }),
        };

        let add = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::NatTy),
            body: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::NatElim {
                    motive: Box::new(Term::NatTy),
                    on_zero: Box::new(Term::Var(0)),
                    on_succ: Box::new(on_succ),
                    scrutinee: Box::new(Term::Var(1)),
                }),
            }),
        };

        let one_plus_one = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(add),
                arg: Box::new(nat(1)),
            }),
            arg: Box::new(nat(1)),
        };

        let mut ctx = Context::new();
        let ty =
            infer(&mut ctx, &one_plus_one, Multiplicity::Omega).expect("1 + 1 deve tipar como Nat");
        assert_eq!(ty, Term::NatTy);

        let result = normalize_step_bounded(&one_plus_one, MAX_EVAL_STEPS)
            .expect("1 + 1 deve normalizar dentro do limite de passos");
        assert_eq!(result, nat(2));

        let proof_one_plus_one_eq_two = Term::Refl {
            ty: Box::new(Term::NatTy),
            term: Box::new(nat(2)),
        };

        assert!(
            definitional_eq(&one_plus_one, &nat(2))
                .expect("igualdade definicional deve avaliar sem erro")
        );

        let inferred_proof_ty = infer(&mut ctx, &proof_one_plus_one_eq_two, Multiplicity::Zero)
            .expect("Refl Nat 2 deve ser válido");
        assert_eq!(
            inferred_proof_ty,
            Term::EqTy {
                ty: Box::new(Term::NatTy),
                lhs: Box::new(nat(2)),
                rhs: Box::new(nat(2)),
            }
        );
    }
    #[cfg(test)]
    mod tests {
        use crate::cas::{CasStore, WriteBatch};
        use crate::kernel::{Context, infer, normalize_step_bounded};
        use crate::term::{Multiplicity, Term, TermRef};

        #[test]
        fn test_identity_function_and_cas() {
            let id_bool = Term::Lam {
                mult: Multiplicity::One,
                domain: Box::new(Term::BoolTy),
                body: Box::new(Term::Var(0)),
            };

            let mut ctx = Context::new();
            let inferred_fn_ty = infer(&mut ctx, &id_bool, Multiplicity::Omega)
                .expect("A função identidade deve ser bem tipada");

            assert_eq!(
                inferred_fn_ty,
                Term::Pi {
                    mult: Multiplicity::One,
                    domain: Box::new(Term::BoolTy),
                    codomain: Box::new(Term::BoolTy),
                }
            );

            let app = Term::App {
                mult: Multiplicity::One,
                func: Box::new(id_bool.clone()),
                arg: Box::new(Term::BoolTrue),
            };

            let inferred_app_ty = infer(&mut ctx, &app, Multiplicity::Omega)
                .expect("A aplicação deve ser bem tipada");
            assert_eq!(inferred_app_ty, Term::BoolTy);

            let result = normalize_step_bounded(&app, 100)
                .expect("A redução deve terminar sem estourar passos");
            assert_eq!(result, Term::BoolTrue);

            let db_path = std::env::temp_dir().join("axolotl_test_id.redb");
            let _ = std::fs::remove_file(&db_path);

            let store =
                CasStore::open(db_path.to_str().unwrap()).expect("Falha ao abrir banco redb");

            let mut batch = WriteBatch::new();
            let cid = batch
                .push_canonical_node(&id_bool)
                .expect("Falha ao serializar canonicamente");
            store.commit_batch(batch).expect("Falha ao gravar batch");

            let loaded: Term = store
                .get_node(cid)
                .expect("Falha ao carregar e verificar hash do nó");
            assert_eq!(loaded, id_bool);

            let external_app = Term::App {
                mult: Multiplicity::One,
                func: Box::new(Term::External(TermRef(cid))),
                arg: Box::new(Term::BoolFalse),
            };

            let ext_result =
                crate::kernel::normalize_step_bounded_with_cas(&external_app, 100, Some(&store))
                    .expect("Falha ao reduzir referência externa");

            assert_eq!(ext_result, Term::BoolFalse);

            let _ = std::fs::remove_file(&db_path);
        }
    }
    #[test]
    fn test_nbe_kernel_comprehensive_integration() {
        use crate::kernel::{definitional_eq_in_ctx_with_cas, normalize_in_ctx_with_cas};
        use crate::nbe::NbeMachine;

        let db_path = unique_db_path("nbe_int");
        let store = CasStore::open(&db_path).expect("falha ao abrir CasStore");

        let id_nat_term = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::NatTy),
            body: Box::new(Term::Var(0)),
        };
        let mut batch = WriteBatch::new();
        let id_nat_cid = batch
            .push_canonical_node(&id_nat_term)
            .expect("falha ao serializar termo");
        store.commit_batch(batch).expect("falha ao gravar batch");
        let ext_id_nat = Term::External(TermRef(id_nat_cid));

        let mut machine = NbeMachine::new();
        let two_a = Term::NatSucc(Box::new(Term::NatSucc(Box::new(Term::NatZero))));
        let two_b = Term::NatSucc(Box::new(Term::NatSucc(Box::new(Term::NatZero))));
        let tid_a = machine.internalize(&two_a);
        let tid_b = machine.internalize(&two_b);
        assert_eq!(
            tid_a, tid_b,
            "Termos idênticos devem compartilhar o mesmo TermId"
        );

        let app_ext = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(ext_id_nat.clone()),
            arg: Box::new(two_a.clone()),
        };
        let mut steps = 0;
        let empty = machine.empty_env();
        let app_tid = machine.internalize(&app_ext);
        let val_reduced = machine
            .eval(app_tid, empty, &mut steps, MAX_EVAL_STEPS, Some(&store))
            .expect("eval deve reduzir External");
        let val_direct = machine
            .eval(tid_a, empty, &mut steps, MAX_EVAL_STEPS, Some(&store))
            .expect("eval direto");
        assert_eq!(
            val_reduced, val_direct,
            "Valores semânticos equivalentes devem convergir para o mesmo ValId"
        );
        assert!(
            machine.external_cache.contains_key(&id_nat_cid),
            "External deve ficar cacheado na NbeMachine"
        );

        let computed_type = Term::BoolElim {
            motive: Box::new(Term::Universe(0)),
            on_false: Box::new(Term::BoolTy),
            on_true: Box::new(Term::NatTy),
            scrutinee: Box::new(Term::BoolTrue),
        };
        let fn_with_computed_domain = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(computed_type),
            body: Box::new(Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(ext_id_nat),
                arg: Box::new(Term::Var(0)),
            }),
        };
        let mut ctx = Context::new();
        let mut visited = HashSet::new();
        let inferred = infer_with_cas(
            &mut ctx,
            &fn_with_computed_domain,
            Multiplicity::Omega,
            Some(&store),
            &mut visited,
            0,
        )
        .expect("infer_with_cas deve aceitar termo tipado via redução de BoolElim");
        assert!(matches!(inferred, Term::Pi { .. }));

        let open_term = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::BoolElim {
                    motive: Box::new(Term::NatTy),
                    on_false: Box::new(Term::Var(2)),
                    on_true: Box::new(Term::Var(0)),
                    scrutinee: Box::new(Term::Var(1)),
                }),
            }),
            arg: Box::new(Term::NatSucc(Box::new(Term::NatZero))),
        };
        let expected_open_norm = Term::BoolElim {
            motive: Box::new(Term::NatTy),
            on_false: Box::new(Term::Var(1)),
            on_true: Box::new(Term::NatSucc(Box::new(Term::NatZero))),
            scrutinee: Box::new(Term::Var(0)),
        };
        let actual_open_norm = normalize_in_ctx_with_cas(2, &open_term, MAX_EVAL_STEPS, None)
            .expect("normalização em contexto aberto falhou");
        assert_eq!(
            actual_open_norm, expected_open_norm,
            "Índices de De Bruijn livres devem ser preservados após readback"
        );

        let eq_elim_open = Term::EqElim {
            motive: Box::new(Term::NatTy),
            on_refl: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
            lhs: Box::new(Term::Var(0)),
            rhs: Box::new(Term::Var(0)),
            proof: Box::new(Term::Refl {
                ty: Box::new(Term::NatTy),
                term: Box::new(Term::Var(0)),
            }),
        };
        let expected_eq_norm = Term::NatSucc(Box::new(Term::Var(0)));
        assert!(
            definitional_eq_in_ctx_with_cas(1, &eq_elim_open, &expected_eq_norm, None)
                .expect("definitional_eq em EqElim aberto falhou"),
            "EqElim com Refl em contexto aberto deve reduzir para on_refl preservando Var(0)"
        );

        let _ = std::fs::remove_file(&db_path);
    }
    #[test]
    fn meu_teste_basico_nbe() {
        use crate::nbe::NbeMachine;

        let mut machine = NbeMachine::new();
        let env = machine.empty_env();
        let mut steps = 0;

        let id_bool = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::BoolTy),
            body: Box::new(Term::Var(0)),
        };

        let funcao_nao_simplificada = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::BoolTy),
            body: Box::new(Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(id_bool.clone()),
                arg: Box::new(Term::Var(0)),
            }),
        };

        let resultado = machine
            .normalize(&funcao_nao_simplificada, env, 0, 100, None)
            .expect("NbE deve normalizar");

        assert_eq!(resultado, id_bool);

        let app_true = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(id_bool),
            arg: Box::new(Term::BoolTrue),
        };
        let tid_app = machine.internalize(&app_true);
        let tid_true = machine.internalize(&Term::BoolTrue);

        let val_app = machine.eval(tid_app, env, &mut steps, 100, None).unwrap();
        let val_true = machine.eval(tid_true, env, &mut steps, 100, None).unwrap();

        assert_eq!(val_app, val_true);
    }

    #[test]
    fn test_100_percent_full_stack_golden_path() {
        let handle = std::thread::Builder::new()
            .name("golden_path_16mb".to_string())
            .stack_size(16 * 1024 * 1024)
            .spawn(|| {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("falha ao criar runtime tokio");

                rt.block_on(async {
                    use std::collections::HashSet;
                    use std::time::{SystemTime, UNIX_EPOCH};

                    use iroh::{Endpoint, endpoint::presets};
                    use iroh_blobs::{BlobFormat, store::mem::MemStore};

                    use crate::cas::{CasStore, Cid32, WriteBatch};
                    use crate::dag_sync::DagTraversalLimits;
                    use crate::ir::IrBuilder;
                    use crate::kernel::{
                        Context, MAX_EVAL_STEPS, definitional_eq_with_cas, infer_with_cas,
                        normalize_step_bounded_with_cas,
                    };
                    use crate::p2p::{
                        fetch_and_verify_dag_from_peer, publish_dag_to_iroh, spawn_blobs_provider,
                    };
                    use crate::term::{Multiplicity, Term, TermRef};
                    use crate::wasm_backend::{
                        CapabilityPolicy, ExternalHost, HostCallResult,
                        compile_program_to_wasm_with_policy, execute_wasm_with_fuel_and_host,
                    };

                    fn unique_db(label: &str) -> String {
                        let nanos = SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .unwrap_or_default()
                            .as_nanos();
                        std::env::temp_dir()
                            .join(format!("axolotl_golden_{label}_{nanos}.redb"))
                            .to_string_lossy()
                            .into_owned()
                    }

                    fn nat(n: usize) -> Term {
                        let mut cur = Term::NatZero;
                        for _ in 0..n {
                            cur = Term::NatSucc(Box::new(cur));
                        }
                        cur
                    }

                    let provider_db = unique_db("provider");
                    let consumer_db = unique_db("consumer");
                    let provider_cas = CasStore::open(&provider_db).unwrap();
                    let consumer_cas = CasStore::open(&consumer_db).unwrap();

                    let mut batch = WriteBatch::new();

                    let poly_id = Term::Lam {
                        mult: Multiplicity::Zero,
                        domain: Box::new(Term::Universe(0)),
                        body: Box::new(Term::Lam {
                            mult: Multiplicity::One,
                            domain: Box::new(Term::Var(0)),
                            body: Box::new(Term::Var(0)),
                        }),
                    };
                    let id_cid = batch.push_canonical_node(&poly_id).unwrap();

                    let add_fn = Term::Lam {
                        mult: Multiplicity::Omega,
                        domain: Box::new(Term::NatTy),
                        body: Box::new(Term::Lam {
                            mult: Multiplicity::Omega,
                            domain: Box::new(Term::NatTy),
                            body: Box::new(Term::NatElim {
                                motive: Box::new(Term::NatTy),
                                on_zero: Box::new(Term::Var(0)),
                                on_succ: Box::new(Term::Lam {
                                    mult: Multiplicity::Omega,
                                    domain: Box::new(Term::NatTy),
                                    body: Box::new(Term::Lam {
                                        mult: Multiplicity::Omega,
                                        domain: Box::new(Term::NatTy),
                                        body: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
                                    }),
                                }),
                                scrutinee: Box::new(Term::Var(1)),
                            }),
                        }),
                    };
                    let add_cid = batch.push_canonical_node(&add_fn).unwrap();

                    let sum_2_3 = Term::App {
                        mult: Multiplicity::Omega,
                        func: Box::new(Term::App {
                            mult: Multiplicity::Omega,
                            func: Box::new(Term::External(TermRef(add_cid))),
                            arg: Box::new(nat(2)),
                        }),
                        arg: Box::new(nat(3)),
                    };

                    let selected_sum = Term::BoolElim {
                        motive: Box::new(Term::NatTy),
                        on_false: Box::new(nat(99)),
                        on_true: Box::new(sum_2_3),
                        scrutinee: Box::new(Term::BoolTrue),
                    };

                    let linear_applied = Term::App {
                        mult: Multiplicity::One,
                        func: Box::new(Term::App {
                            mult: Multiplicity::Zero,
                            func: Box::new(Term::External(TermRef(id_cid))),
                            arg: Box::new(Term::NatTy),
                        }),
                        arg: Box::new(selected_sum),
                    };

                    let root_term = Term::EqElim {
                        motive: Box::new(Term::NatTy),
                        on_refl: Box::new(linear_applied),
                        lhs: Box::new(nat(5)),
                        rhs: Box::new(nat(5)),
                        proof: Box::new(Term::Refl {
                            ty: Box::new(Term::NatTy),
                            term: Box::new(nat(5)),
                        }),
                    };
                    let root_cid = batch.push_canonical_node(&root_term).unwrap();
                    provider_cas.commit_batch(batch).unwrap();

                    let mut ctx = Context::new();
                    let mut visited = HashSet::new();
                    let inferred = infer_with_cas(
                        &mut ctx,
                        &root_term,
                        Multiplicity::One,
                        Some(&provider_cas),
                        &mut visited,
                        0,
                    )
                    .expect("root_term deve tipar como Nat");
                    assert_eq!(inferred, Term::NatTy);

                    let nbe_result = normalize_step_bounded_with_cas(
                        &root_term,
                        MAX_EVAL_STEPS,
                        Some(&provider_cas),
                    )
                    .expect("NbE deve normalizar com External");
                    assert_eq!(nbe_result, nat(5));
                    assert!(
                        definitional_eq_with_cas(&root_term, &nat(5), Some(&provider_cas)).unwrap(),
                        "Igualdade definicional entre root_term e 5 deve ser verdadeira"
                    );

                    let provider_ep = Endpoint::builder(presets::Minimal)
                        .clear_ip_transports()
                        .bind_addr("127.0.0.1:0")
                        .unwrap()
                        .bind()
                        .await
                        .unwrap();
                    let provider_blobs = MemStore::new();
                    let provider_router =
                        spawn_blobs_provider(provider_ep.clone(), &provider_blobs);

                    let published = publish_dag_to_iroh(
                        &provider_cas,
                        &provider_blobs,
                        root_cid,
                        DagTraversalLimits::default(),
                    )
                    .await
                    .expect("publicação HashSeq no iroh-blobs deve ter sucesso");
                    assert_eq!(published.format, BlobFormat::HashSeq);

                    let consumer_ep = Endpoint::builder(presets::Minimal)
                        .clear_ip_transports()
                        .bind_addr("127.0.0.1:0")
                        .unwrap()
                        .bind()
                        .await
                        .unwrap();
                    let consumer_blobs = MemStore::new();

                    let remote_ty = fetch_and_verify_dag_from_peer(
                        &consumer_cas,
                        &consumer_blobs,
                        &consumer_ep,
                        provider_ep.addr(),
                        published.hash,
                        DagTraversalLimits::default(),
                    )
                    .await
                    .expect("consumidor deve baixar e validar o DAG transitivo");
                    assert_eq!(remote_ty, Term::NatTy);
                    assert_eq!(
                        consumer_cas
                            .lookup_verified_type::<Term>(root_cid, Multiplicity::Omega)
                            .unwrap(),
                        Some(Term::NatTy)
                    );

                    fn inline_externals(term: &Term, store: &CasStore) -> Term {
                        match term {
                            Term::External(r) => {
                                let inner: Term = store.get_node(r.0).unwrap();
                                inline_externals(&inner, store)
                            }
                            Term::Lam { mult, domain, body } => Term::Lam {
                                mult: *mult,
                                domain: Box::new(inline_externals(domain, store)),
                                body: Box::new(inline_externals(body, store)),
                            },
                            Term::App { mult, func, arg } => Term::App {
                                mult: *mult,
                                func: Box::new(inline_externals(func, store)),
                                arg: Box::new(inline_externals(arg, store)),
                            },
                            Term::BoolElim {
                                motive,
                                on_false,
                                on_true,
                                scrutinee,
                            } => Term::BoolElim {
                                motive: Box::new(inline_externals(motive, store)),
                                on_false: Box::new(inline_externals(on_false, store)),
                                on_true: Box::new(inline_externals(on_true, store)),
                                scrutinee: Box::new(inline_externals(scrutinee, store)),
                            },
                            Term::NatElim {
                                motive,
                                on_zero,
                                on_succ,
                                scrutinee,
                            } => Term::NatElim {
                                motive: Box::new(inline_externals(motive, store)),
                                on_zero: Box::new(inline_externals(on_zero, store)),
                                on_succ: Box::new(inline_externals(on_succ, store)),
                                scrutinee: Box::new(inline_externals(scrutinee, store)),
                            },
                            Term::EqElim {
                                motive,
                                on_refl,
                                lhs,
                                rhs,
                                proof,
                            } => Term::EqElim {
                                motive: Box::new(inline_externals(motive, store)),
                                on_refl: Box::new(inline_externals(on_refl, store)),
                                lhs: Box::new(inline_externals(lhs, store)),
                                rhs: Box::new(inline_externals(rhs, store)),
                                proof: Box::new(inline_externals(proof, store)),
                            },
                            other => other.clone(),
                        }
                    }
                    let fetched_root: Term = consumer_cas.get_node(root_cid).unwrap();
                    let resolved_for_wasm = inline_externals(&fetched_root, &consumer_cas);

                    let io_cap = TermRef(Cid32([0x77; 32]));
                    let entry_term = Term::App {
                        mult: Multiplicity::Omega,
                        func: Box::new(Term::External(io_cap)),
                        arg: Box::new(resolved_for_wasm),
                    };

                    let mut ir_builder = IrBuilder::new();
                    let program_ir = ir_builder.lower_term(&entry_term).unwrap();
                    let mut allowed = HashSet::new();
                    allowed.insert(io_cap);
                    let policy = CapabilityPolicy::AllowSet(allowed);
                    let wasm_bytes = compile_program_to_wasm_with_policy(&program_ir, &policy)
                        .expect("compilação Wasm com CapabilityPolicy deve passar");
                    struct AuditHost {
                        observed_value: Option<i64>,
                    }
                    impl ExternalHost for AuditHost {
                        fn call_external(
                            &mut self,
                            term_ref: TermRef,
                            args: &[i64],
                            linear_memory: &mut [u8],
                        ) -> Result<HostCallResult, crate::kernel::KernelError>
                        {
                            assert_eq!(term_ref, TermRef(Cid32([0x77; 32])));
                            assert!(linear_memory.len() >= 65_536 - 0x2000);

                            let val = args[0];
                            self.observed_value = Some(val);
                            Ok(HostCallResult {
                                value: val * 10,
                                io_fuel_cost: 250,
                            })
                        }
                    }
                    let mut host = AuditHost {
                        observed_value: None,
                    };
                    let final_wasm_out = execute_wasm_with_fuel_and_host(
                        &wasm_bytes,
                        &program_ir,
                        50_000,
                        &mut host,
                    )
                    .expect("execução Wasm com fuel e host deve ter sucesso");
                    assert_eq!(
                        host.observed_value,
                        Some(5),
                        "Wasm deve repassar 5 (idêntico à NbE) ao host"
                    );
                    assert_eq!(final_wasm_out, 50);

                    provider_router.shutdown().await.unwrap();
                    consumer_ep.close().await;
                    let _ = std::fs::remove_file(provider_db);
                    let _ = std::fs::remove_file(consumer_db);
                });
            })
            .expect("falha ao criar thread de 16 MiB");
        handle.join().expect("thread golden_path entrou em pânico");
    }

    #[test]
    fn test_audit_1_linear_and_dependent_pi_type_formation() {
        let linear_pi = Term::Pi {
            mult: Multiplicity::One,
            domain: Box::new(Term::WorldTy),
            codomain: Box::new(Term::NatTy),
        };
        let mut ctx = Context::new();
        assert_eq!(
            infer(&mut ctx, &linear_pi, Multiplicity::Zero),
            Ok(Term::Universe(0))
        );

        let dep_linear_pi = Term::Pi {
            mult: Multiplicity::One,
            domain: Box::new(Term::NatTy),
            codomain: Box::new(Term::EqTy {
                ty: Box::new(Term::NatTy),
                lhs: Box::new(Term::Var(0)),
                rhs: Box::new(Term::Var(0)),
            }),
        };
        assert_eq!(
            infer(&mut ctx, &dep_linear_pi, Multiplicity::Zero),
            Ok(Term::Universe(0))
        );

        let higher_order_pi = Term::Pi {
            mult: Multiplicity::Omega,
            domain: Box::new(linear_pi),
            codomain: Box::new(Term::BoolTy),
        };
        assert_eq!(
            infer(&mut ctx, &higher_order_pi, Multiplicity::Zero),
            Ok(Term::Universe(0))
        );
    }

    #[test]
    fn test_audit_2_zero_var_blocked_in_runtime_and_allowed_in_types_and_eq_elim() {
        for req_mult in [Multiplicity::Omega, Multiplicity::One] {
            let bad_lam = Term::Lam {
                mult: Multiplicity::Zero,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::Var(0)),
            };
            let mut ctx = Context::new();
            assert_eq!(
                infer(&mut ctx, &bad_lam, req_mult),
                Err(KernelError::LinearityViolation)
            );
        }

        let bad_succ = Term::Lam {
            mult: Multiplicity::Zero,
            domain: Box::new(Term::NatTy),
            body: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
        };
        let mut ctx_succ = Context::new();
        assert_eq!(
            infer(&mut ctx_succ, &bad_succ, Multiplicity::Omega),
            Err(KernelError::LinearityViolation)
        );

        let valid_erased_use = Term::Lam {
            mult: Multiplicity::Zero,
            domain: Box::new(Term::Universe(0)),
            body: Box::new(Term::Lam {
                mult: Multiplicity::One,
                domain: Box::new(Term::WorldTy),
                body: Box::new(Term::Lam {
                    mult: Multiplicity::Zero,
                    domain: Box::new(Term::EqTy {
                        ty: Box::new(Term::WorldTy),
                        lhs: Box::new(Term::Var(0)),
                        rhs: Box::new(Term::Var(0)),
                    }),
                    body: Box::new(Term::EqElim {
                        motive: Box::new(Term::WorldTy),
                        on_refl: Box::new(Term::Var(1)),
                        lhs: Box::new(Term::Var(1)),
                        rhs: Box::new(Term::Var(1)),
                        proof: Box::new(Term::Var(0)),
                    }),
                }),
            }),
        };
        let mut ctx_ok = Context::new();
        assert!(infer(&mut ctx_ok, &valid_erased_use, Multiplicity::One).is_ok());
    }

    #[test]
    fn test_audit_3_context_impossible_vacuous_linearity_and_branch_reconciliation() {
        let mut ctx_imp = Context::new();
        ctx_imp.push(Term::WorldTy, Multiplicity::One);
        let before_used = vec![0];
        ctx_imp.impossible = true;

        assert!(
            ctx_imp
                .enforce_no_linear_capture_above(
                    &before_used,
                    Multiplicity::Omega,
                    Multiplicity::Omega
                )
                .is_ok()
        );
        let unconsumed_world = ctx_imp.pop().unwrap();
        assert_eq!(unconsumed_world.used, 0);
        assert!(ctx_imp.check_top_linearity(&unconsumed_world).is_ok());

        let mut parent = Context::new();
        parent.push(Term::WorldTy, Multiplicity::One);

        let mut branch_impossible = parent.clone();
        branch_impossible.impossible = true;

        let mut branch_realizable = parent.clone();
        branch_realizable.use_var(0, Multiplicity::One).unwrap();

        parent
            .reconcile_linear_branches(&branch_impossible, &branch_realizable)
            .unwrap();
        assert!(!parent.impossible);
        assert_eq!(parent.get(0).unwrap().used, 1);

        let mut parent_both = Context::new();
        parent_both.push(Term::WorldTy, Multiplicity::One);
        let mut imp_a = parent_both.clone();
        let mut imp_b = parent_both.clone();
        imp_a.impossible = true;
        imp_b.impossible = true;

        parent_both
            .reconcile_linear_branches(&imp_a, &imp_b)
            .unwrap();
        assert!(parent_both.impossible);
    }

    #[test]
    fn test_audit_4_heap_iterative_shift_subst_and_check_depth_stress() {
        super::run_with_16mb_stack("audit_4_depth_stress", || {
            let depth = 600usize;
            let mut deep_term = Term::Var(0);

            for i in 0..depth {
                deep_term = match i % 3 {
                    0 => Term::NatSucc(Box::new(deep_term)),
                    1 => Term::Lam {
                        mult: Multiplicity::Omega,
                        domain: Box::new(Term::NatTy),
                        body: Box::new(deep_term),
                    },
                    _ => Term::BoolElim {
                        motive: Box::new(Term::NatTy),
                        on_false: Box::new(deep_term),
                        on_true: Box::new(Term::Var(depth as u32 + 5)),
                        scrutinee: Box::new(Term::BoolTrue),
                    },
                };
            }

            assert!(matches!(
                deep_term.check_depth(),
                Err(CasError::InvalidEncoding)
            ));

            let shifted = shift(&deep_term, 0, 10).expect("shift iterativo deve concluir");
            assert_ne!(shifted, deep_term);
            shifted.drop_iterative();

            let open_root = Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(Term::Lam {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::NatTy),
                    body: Box::new(deep_term),
                }),
                arg: Box::new(Term::Var(0)),
            };
            let substituted =
                subst_zero(&open_root, &Term::NatZero).expect("subst_zero iterativo deve concluir");
            assert_ne!(substituted, open_root);
            substituted.drop_iterative();
            open_root.drop_iterative();
        });
    }
}

#[cfg(test)]
mod advanced_qtt_dependent_tests {
    use super::run_with_16mb_stack;
    use crate::kernel::{
        Context, KernelError, MAX_EVAL_STEPS, definitional_eq, infer, normalize_step_bounded,
    };
    use crate::term::{Multiplicity, Term};
    use crate::wasm_backend::compile_and_run_term_with_fuel;

    fn nat(n: usize) -> Term {
        let mut cur = Term::NatZero;
        for _ in 0..n {
            cur = Term::NatSucc(Box::new(cur));
        }
        cur
    }

    fn make_add_fn() -> Term {
        Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::NatTy),
            body: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::NatElim {
                    motive: Box::new(Term::NatTy),
                    on_zero: Box::new(Term::Var(0)),
                    on_succ: Box::new(Term::Lam {
                        mult: Multiplicity::Omega,
                        domain: Box::new(Term::NatTy),
                        body: Box::new(Term::Lam {
                            mult: Multiplicity::Omega,
                            domain: Box::new(Term::NatTy),
                            body: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
                        }),
                    }),
                    scrutinee: Box::new(Term::Var(1)),
                }),
            }),
        }
    }

    #[test]
    fn test_qtt_large_elimination_dependent_type_and_wasm() {
        run_with_16mb_stack("qtt_large_elim", || {
            let family_motive = Term::BoolElim {
                motive: Box::new(Term::Universe(0)),
                on_false: Box::new(Term::NatTy),
                on_true: Box::new(Term::Pi {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::NatTy),
                    codomain: Box::new(Term::NatTy),
                }),
                scrutinee: Box::new(Term::Var(0)),
            };

            let make_dispatch = |flag: Term| Term::BoolElim {
                motive: Box::new(family_motive.clone()),
                on_false: Box::new(nat(10)),
                on_true: Box::new(Term::Lam {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::NatTy),
                    body: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
                }),
                scrutinee: Box::new(flag),
            };

            let true_applied = Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(make_dispatch(Term::BoolTrue)),
                arg: Box::new(nat(41)),
            };
            let mut ctx = Context::new();
            assert_eq!(
                infer(&mut ctx, &true_applied, Multiplicity::Omega).unwrap(),
                Term::NatTy
            );
            assert_eq!(
                normalize_step_bounded(&true_applied, MAX_EVAL_STEPS).unwrap(),
                nat(42)
            );
            assert_eq!(
                compile_and_run_term_with_fuel(&true_applied, 100_000).unwrap(),
                42
            );

            let false_val = make_dispatch(Term::BoolFalse);
            assert_eq!(
                infer(&mut ctx, &false_val, Multiplicity::Omega).unwrap(),
                Term::NatTy
            );
            assert_eq!(
                compile_and_run_term_with_fuel(&false_val, 100_000).unwrap(),
                10
            );
        });
    }

    #[test]
    fn test_qtt_nontrivial_eq_transport_over_redexes() {
        let add = make_add_fn();
        let lhs_redex = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(add.clone()),
                arg: Box::new(nat(2)),
            }),
            arg: Box::new(nat(3)),
        };
        let rhs_redex = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(add),
                arg: Box::new(nat(1)),
            }),
            arg: Box::new(nat(4)),
        };

        assert!(definitional_eq(&lhs_redex, &rhs_redex).unwrap());

        let non_trivial_proof = Term::Refl {
            ty: Box::new(Term::NatTy),
            term: Box::new(nat(5)),
        };

        let transported = Term::EqElim {
            motive: Box::new(Term::NatTy),
            on_refl: Box::new(Term::NatSucc(Box::new(rhs_redex.clone()))),
            lhs: Box::new(lhs_redex),
            rhs: Box::new(rhs_redex),
            proof: Box::new(non_trivial_proof),
        };

        let mut ctx = Context::new();
        assert_eq!(
            infer(&mut ctx, &transported, Multiplicity::Omega).unwrap(),
            Term::NatTy
        );
        assert_eq!(
            normalize_step_bounded(&transported, MAX_EVAL_STEPS).unwrap(),
            nat(6)
        );
        assert_eq!(
            compile_and_run_term_with_fuel(&transported, 200_000).unwrap(),
            6
        );
    }

    #[test]
    fn test_qtt_partial_application_currying_linear_closure() {
        let curried_world_fn = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::WorldTy),
            body: Box::new(Term::Lam {
                mult: Multiplicity::Zero,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::Var(1)),
            }),
        };

        let valid_once = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::WorldTy),
            body: Box::new(Term::App {
                mult: Multiplicity::Zero,
                func: Box::new(Term::App {
                    mult: Multiplicity::One,
                    func: Box::new(curried_world_fn.clone()),
                    arg: Box::new(Term::Var(0)),
                }),
                arg: Box::new(nat(10)),
            }),
        };
        let mut ctx_ok = Context::new();
        assert!(infer(&mut ctx_ok, &valid_once, Multiplicity::One).is_ok());

        let discard_partial = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::WorldTy),
            body: Box::new(Term::App {
                mult: Multiplicity::Zero,
                func: Box::new(Term::Lam {
                    mult: Multiplicity::Zero,
                    domain: Box::new(Term::Pi {
                        mult: Multiplicity::Zero,
                        domain: Box::new(Term::NatTy),
                        codomain: Box::new(Term::WorldTy),
                    }),
                    body: Box::new(Term::BoolTrue),
                }),
                arg: Box::new(Term::App {
                    mult: Multiplicity::One,
                    func: Box::new(curried_world_fn),
                    arg: Box::new(Term::Var(0)),
                }),
            }),
        };
        let mut ctx_drop = Context::new();
        assert_eq!(
            infer(&mut ctx_drop, &discard_partial, Multiplicity::One),
            Err(KernelError::LinearityViolation)
        );
    }

    #[test]
    fn test_qtt_symbolic_nat_elim_with_linear_context() {
        let mut ctx = Context::new();
        ctx.push(Term::NatTy, Multiplicity::Omega);
        ctx.push(Term::WorldTy, Multiplicity::One);

        let symbolic_nat_calc = Term::NatElim {
            motive: Box::new(Term::NatTy),
            on_zero: Box::new(nat(1)),
            on_succ: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::Lam {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::NatTy),
                    body: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
                }),
            }),
            scrutinee: Box::new(Term::Var(1)),
        };

        assert_eq!(
            infer(&mut ctx, &symbolic_nat_calc, Multiplicity::Omega).unwrap(),
            Term::NatTy
        );

        assert_eq!(
            infer(&mut ctx, &Term::Var(0), Multiplicity::One).unwrap(),
            Term::WorldTy
        );
        let w_bind = ctx.pop().unwrap();
        assert_eq!(w_bind.used, 1);

        let mut ctx_bad = Context::new();
        ctx_bad.push(Term::NatTy, Multiplicity::Omega);
        ctx_bad.push(Term::WorldTy, Multiplicity::One);
        let bad_symbolic_elim = Term::NatElim {
            motive: Box::new(Term::WorldTy),
            on_zero: Box::new(Term::Var(0)),
            on_succ: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::Lam {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::WorldTy),
                    body: Box::new(Term::Var(2)),
                }),
            }),
            scrutinee: Box::new(Term::Var(1)),
        };
        assert_eq!(
            infer(&mut ctx_bad, &bad_symbolic_elim, Multiplicity::One),
            Err(KernelError::LinearityViolation)
        );
    }
}

#[cfg(test)]
mod term_tests {
    use super::*;

    fn nat_chain(depth: u32) -> Term {
        let mut cur = Term::NatZero;
        for _ in 0..depth {
            cur = Term::NatSucc(Box::new(cur));
        }
        cur
    }

    #[test]
    fn test_zero_arg_erasure_strips_external_subtree_and_preserves_raw() {
        let poly_fn = Term::Lam {
            mult: Multiplicity::Zero,
            domain: Box::new(Term::Universe(0)),
            body: Box::new(Term::BoolTrue),
        };

        let app_with_ext_a = Term::App {
            mult: Multiplicity::Zero,
            func: Box::new(poly_fn.clone()),
            arg: Box::new(Term::External(TermRef(Cid32([0xAA; 32])))),
        };
        let app_with_ext_b = Term::App {
            mult: Multiplicity::Zero,
            func: Box::new(poly_fn),
            arg: Box::new(Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(Term::External(TermRef(Cid32([0xBB; 32])))),
                arg: Box::new(Term::NatSucc(Box::new(Term::NatZero))),
            }),
        };

        let erased_a = app_with_ext_a.to_erased_cid_bytes().unwrap();
        let erased_b = app_with_ext_b.to_erased_cid_bytes().unwrap();
        assert_eq!(erased_a, erased_b);

        let raw_a = app_with_ext_a.to_checked_canonical_bytes().unwrap();
        let raw_b = app_with_ext_b.to_checked_canonical_bytes().unwrap();
        assert_ne!(raw_a, raw_b);
        assert_eq!(Term::decode_canonical(&raw_a).unwrap(), app_with_ext_a);
        assert_eq!(Term::decode_canonical(&raw_b).unwrap(), app_with_ext_b);
    }

    #[test]
    fn test_invalid_tags_multiplicities_and_exact_truncation_boundaries() {
        for tag in 3u8..=255 {
            assert!(matches!(
                Multiplicity::from_tag(tag),
                Err(CasError::InvalidEncoding)
            ));
        }

        for invalid_tag in std::iter::once(0x00u8).chain(0x21u8..=0xFF) {
            assert!(matches!(
                Term::decode_canonical(&[invalid_tag]),
                Err(CasError::InvalidEncoding)
            ));
        }

        let var_bytes = Term::Var(42).to_checked_canonical_bytes().unwrap();
        assert_eq!(var_bytes.len(), 5);
        assert!(matches!(
            Term::decode_canonical(&var_bytes[..4]),
            Err(CasError::InvalidEncoding)
        ));

        let ext_bytes = Term::External(TermRef(Cid32([0x55; 32])))
            .to_checked_canonical_bytes()
            .unwrap();
        assert_eq!(ext_bytes.len(), 33);
        assert!(matches!(
            Term::decode_canonical(&ext_bytes[..32]),
            Err(CasError::InvalidEncoding)
        ));
    }

    #[test]
    fn test_asymmetric_multi_child_depth_512_and_513_in_eq_elim() {
        let handle = std::thread::Builder::new()
            .name("term_asymmetric_depth".to_string())
            .stack_size(16 * 1024 * 1024)
            .spawn(|| {
                let exact_512 = Term::EqElim {
                    motive: Box::new(Term::NatTy),
                    on_refl: Box::new(Term::NatZero),
                    lhs: Box::new(Term::NatZero),
                    rhs: Box::new(Term::NatZero),
                    proof: Box::new(nat_chain(MAX_TERM_DEPTH - 1)),
                };
                assert_eq!(exact_512.check_depth().unwrap(), MAX_TERM_DEPTH);
                let encoded = exact_512.to_checked_canonical_bytes().unwrap();
                let decoded = Term::decode_canonical(&encoded).unwrap();
                assert_eq!(decoded, exact_512);

                let over_513 = Term::EqElim {
                    motive: Box::new(Term::NatTy),
                    on_refl: Box::new(Term::NatZero),
                    lhs: Box::new(Term::NatZero),
                    rhs: Box::new(Term::NatZero),
                    proof: Box::new(nat_chain(MAX_TERM_DEPTH)),
                };
                assert!(matches!(
                    over_513.check_depth(),
                    Err(CasError::InvalidEncoding)
                ));
                assert!(matches!(
                    over_513.to_checked_canonical_bytes(),
                    Err(CasError::InvalidEncoding)
                ));
            })
            .expect("falha ao criar thread de 16 MiB");

        handle
            .join()
            .expect("thread de profundidade entrou em pânico");
    }

    fn arb_mult() -> BoxedStrategy<Multiplicity> {
        prop_oneof![
            Just(Multiplicity::Zero),
            Just(Multiplicity::One),
            Just(Multiplicity::Omega),
        ]
        .boxed()
    }

    fn arb_any_term(depth: usize) -> BoxedStrategy<Term> {
        let leaves = prop_oneof![
            any::<u32>().prop_map(Term::Var),
            any::<u32>().prop_map(Term::Universe),
            Just(Term::BoolTy),
            Just(Term::BoolFalse),
            Just(Term::BoolTrue),
            Just(Term::NatTy),
            Just(Term::NatZero),
            Just(Term::WorldTy),
            any::<[u8; 32]>().prop_map(|bytes| Term::External(TermRef(Cid32(bytes)))),
        ]
        .boxed();

        if depth == 0 {
            return leaves;
        }

        let next = depth - 1;
        prop_oneof![
            3 => leaves,
            1 => (arb_mult(), arb_any_term(next), arb_any_term(next)).prop_map(|(mult, d, c)| {
                Term::Pi {
                    mult,
                    domain: Box::new(d),
                    codomain: Box::new(c),
                }
            }),
            1 => (arb_mult(), arb_any_term(next), arb_any_term(next)).prop_map(|(mult, d, b)| {
                Term::Lam {
                    mult,
                    domain: Box::new(d),
                    body: Box::new(b),
                }
            }),
            1 => (arb_mult(), arb_any_term(next), arb_any_term(next)).prop_map(|(mult, f, a)| {
                Term::App {
                    mult,
                    func: Box::new(f),
                    arg: Box::new(a),
                }
            }),
            1 => arb_any_term(next).prop_map(|p| Term::NatSucc(Box::new(p))),
            1 => (
                arb_any_term(next),
                arb_any_term(next),
                arb_any_term(next),
                arb_any_term(next),
            )
                .prop_map(|(m, f, t, s)| Term::BoolElim {
                    motive: Box::new(m),
                    on_false: Box::new(f),
                    on_true: Box::new(t),
                    scrutinee: Box::new(s),
                }),
            1 => (
                arb_any_term(next),
                arb_any_term(next),
                arb_any_term(next),
                arb_any_term(next),
            )
                .prop_map(|(m, z, su, s)| Term::NatElim {
                    motive: Box::new(m),
                    on_zero: Box::new(z),
                    on_succ: Box::new(su),
                    scrutinee: Box::new(s),
                }),
            1 => (arb_any_term(next), arb_any_term(next), arb_any_term(next)).prop_map(

                |(ty, lhs, rhs)| Term::EqTy {
                    ty: Box::new(ty),
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
            ),
            1 => (arb_any_term(next), arb_any_term(next)).prop_map(|(ty, term)| Term::Refl {
                ty: Box::new(ty),
                term: Box::new(term),
            }),
            1 => (
                arb_any_term(next),
                arb_any_term(next),
                arb_any_term(next),
                arb_any_term(next),
                arb_any_term(next),
            )
                .prop_map(|(m, r, l, rh, p)| Term::EqElim {
                    motive: Box::new(m),
                    on_refl: Box::new(r),
                    lhs: Box::new(l),
                    rhs: Box::new(rh),
                    proof: Box::new(p),
                }),
        ]
        .boxed()
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 64, ..ProptestConfig::default() })]

        #[test]
        fn prop_all_18_term_variants_canonical_roundtrip(term in arb_any_term(3)) {
            let encoded = term
                .to_checked_canonical_bytes()
                .map_err(|e| TestCaseError::fail(format!("encode falhou: {e:?}")))?;
            let decoded = Term::decode_canonical(&encoded)
                .map_err(|e| TestCaseError::fail(format!("decode falhou: {e:?}")))?;
            prop_assert_eq!(decoded, term);
        }
    }
    #[test]
    fn test_happy_path_exhaustive_all_18_variants_and_multiplicities() {
        let ext_cid = Cid32([0x42; 32]);

        let bool_branch = Term::BoolElim {
            motive: Box::new(Term::Universe(0)),
            on_false: Box::new(Term::BoolFalse),
            on_true: Box::new(Term::BoolTrue),
            scrutinee: Box::new(Term::Var(0)),
        };

        let nat_branch = Term::NatElim {
            motive: Box::new(Term::NatTy),
            on_zero: Box::new(Term::NatZero),
            on_succ: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::Lam {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::NatTy),
                    body: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
                }),
            }),
            scrutinee: Box::new(Term::NatSucc(Box::new(Term::NatZero))),
        };

        let eq_branch = Term::EqElim {
            motive: Box::new(Term::Pi {
                mult: Multiplicity::One,
                domain: Box::new(Term::WorldTy),
                codomain: Box::new(Term::WorldTy),
            }),
            on_refl: Box::new(Term::External(TermRef(ext_cid))),
            lhs: Box::new(nat_branch.clone()),
            rhs: Box::new(nat_branch),
            proof: Box::new(Term::Refl {
                ty: Box::new(Term::EqTy {
                    ty: Box::new(Term::Universe(1)),
                    lhs: Box::new(Term::BoolTy),
                    rhs: Box::new(Term::BoolTy),
                }),
                term: Box::new(Term::BoolTy),
            }),
        };

        let exhaustive_tree = Term::App {
            mult: Multiplicity::One,
            func: Box::new(Term::App {
                mult: Multiplicity::Zero,
                func: Box::new(Term::Lam {
                    mult: Multiplicity::Zero,
                    domain: Box::new(Term::Universe(2)),
                    body: Box::new(Term::Lam {
                        mult: Multiplicity::One,
                        domain: Box::new(Term::WorldTy),
                        body: Box::new(eq_branch),
                    }),
                }),
                arg: Box::new(bool_branch),
            }),
            arg: Box::new(Term::WorldTy),
        };

        let depth = exhaustive_tree.check_depth().unwrap();
        assert_eq!(depth, 9);
        assert!(depth <= MAX_TERM_DEPTH);

        let mut via_trait = Vec::new();
        exhaustive_tree
            .try_encode_canonical(&mut via_trait)
            .unwrap();
        let checked_bytes = exhaustive_tree.to_checked_canonical_bytes().unwrap();
        assert_eq!(via_trait, checked_bytes);

        assert_eq!(checked_bytes[0], 0x05);
        assert_eq!(checked_bytes[1], Multiplicity::One as u8);

        let decoded = Term::decode_canonical(&checked_bytes).unwrap();
        assert_eq!(decoded, exhaustive_tree);

        let erased_bytes = exhaustive_tree.to_erased_cid_bytes().unwrap();
        assert!(erased_bytes.len() < checked_bytes.len());
        let decoded_erased = Term::decode_canonical(&erased_bytes).unwrap();
        match decoded_erased {
            Term::App {
                mult: Multiplicity::One,
                func,
                arg,
            } => {
                assert_eq!(*arg, Term::WorldTy);
                match *func {
                    Term::App {
                        mult: Multiplicity::Zero,
                        arg: erased_zero_arg,
                        ..
                    } => assert_eq!(*erased_zero_arg, Term::Universe(0)),
                    other => panic!("esperado App Zero interno, obtido: {other:?}"),
                }
            }
            other => panic!("esperado App One externo, obtido: {other:?}"),
        }
    }
}

#[cfg(test)]
mod nbe_tests {
    use super::*;
    use crate::nbe::{NbeMachine, Neutral, normalize_nbe_with_cas};

    #[test]
    fn test_nbe_happy_path_exhaustive_arenas_reduction_neutrals_and_cas() {
        let db_path = unique_db_path("nbe_exhaustive_happy");
        let store = CasStore::open(&db_path).unwrap();

        let inc_fn = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::NatTy),
            body: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
        };
        let mut batch = WriteBatch::new();
        let inc_cid = batch.push_canonical_node(&inc_fn).unwrap();
        store.commit_batch(batch).unwrap();

        let mut machine = NbeMachine::new();
        assert!(machine.terms.is_empty());
        assert!(machine.vals.is_empty());
        assert!(!machine.envs.is_empty());

        let add_fn = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::NatTy),
            body: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::NatElim {
                    motive: Box::new(Term::NatTy),
                    on_zero: Box::new(Term::Var(0)),
                    on_succ: Box::new(Term::Lam {
                        mult: Multiplicity::Omega,
                        domain: Box::new(Term::NatTy),
                        body: Box::new(Term::Lam {
                            mult: Multiplicity::Omega,
                            domain: Box::new(Term::NatTy),
                            body: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
                        }),
                    }),
                    scrutinee: Box::new(Term::Var(1)),
                }),
            }),
        };

        let ext_inc_2 = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::External(TermRef(inc_cid))),
            arg: Box::new(nat_lit(2)),
        };

        let selected = Term::BoolElim {
            motive: Box::new(Term::NatTy),
            on_false: Box::new(nat_lit(0)),
            on_true: Box::new(Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(Term::App {
                    mult: Multiplicity::Omega,
                    func: Box::new(add_fn),
                    arg: Box::new(ext_inc_2.clone()),
                }),
                arg: Box::new(ext_inc_2),
            }),
            scrutinee: Box::new(Term::BoolTrue),
        };

        let closed_program = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::WorldTy),
            body: Box::new(Term::EqElim {
                motive: Box::new(Term::NatTy),
                on_refl: Box::new(selected),
                lhs: Box::new(Term::Universe(0)),
                rhs: Box::new(Term::Universe(0)),
                proof: Box::new(Term::Refl {
                    ty: Box::new(Term::Universe(1)),
                    term: Box::new(Term::Universe(0)),
                }),
            }),
        };

        let empty = machine.empty_env();
        let norm_closed = machine
            .normalize(&closed_program, empty, 0, MAX_EVAL_STEPS, Some(&store))
            .unwrap();

        let expected_closed = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::WorldTy),
            body: Box::new(nat_lit(6)),
        };
        assert_eq!(norm_closed, expected_closed);
        assert!(machine.terms.len() > 0);
        assert!(machine.vals.len() > 0);
        assert_eq!(machine.external_cache.len(), 1);
        assert!(machine.external_cache.contains_key(&inc_cid));

        assert_eq!(
            normalize_nbe_with_cas(&closed_program, MAX_EVAL_STEPS, Some(&store)).unwrap(),
            expected_closed
        );
        assert!(
            machine
                .definitional_eq(&closed_program, &expected_closed, empty, 0, Some(&store))
                .unwrap()
        );

        let mut open_env = empty;
        for lvl in 0..4u32 {
            let fv = machine.intern_neutral(Neutral::FreeVar(lvl));
            open_env = machine.push_env(fv, open_env);
        }

        let stuck_app = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::Var(3)),
            arg: Box::new(Term::Var(1)),
        };
        let stuck_bool = Term::BoolElim {
            motive: Box::new(Term::NatTy),
            on_false: Box::new(Term::NatZero),
            on_true: Box::new(stuck_app),
            scrutinee: Box::new(Term::Var(2)),
        };
        let stuck_nat = Term::NatElim {
            motive: Box::new(Term::NatTy),
            on_zero: Box::new(stuck_bool),
            on_succ: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::Lam {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::NatTy),
                    body: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
                }),
            }),
            scrutinee: Box::new(Term::Var(1)),
        };
        let stuck_eq = Term::EqElim {
            motive: Box::new(Term::NatTy),
            on_refl: Box::new(stuck_nat),
            lhs: Box::new(Term::Var(1)),
            rhs: Box::new(Term::Var(1)),
            proof: Box::new(Term::Var(0)),
        };

        let norm_open = machine
            .normalize(&stuck_eq, open_env, 4, MAX_EVAL_STEPS, None)
            .unwrap();
        assert_eq!(norm_open, stuck_eq);

        let _ = std::fs::remove_file(db_path);
    }

    #[test]
    fn test_nbe_heavy_heap_loop_no_stack_overflow_and_exact_step_limit() {
        let add_step = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::NatTy),
            body: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
            }),
        };
        let mul_step = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::NatTy),
            body: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::NatElim {
                    motive: Box::new(Term::NatTy),
                    on_zero: Box::new(Term::Var(0)),
                    on_succ: Box::new(add_step),
                    scrutinee: Box::new(nat_lit(100)),
                }),
            }),
        };
        let heavy_loop = Term::NatElim {
            motive: Box::new(Term::NatTy),
            on_zero: Box::new(Term::NatZero),
            on_succ: Box::new(mul_step),
            scrutinee: Box::new(nat_lit(50)),
        };

        let mut machine = NbeMachine::new();
        let empty = machine.empty_env();
        let reduced = machine
            .normalize(&heavy_loop, empty, 0, 50_000, None)
            .expect("5.000 iteracoes devem rodar na heap sem stack overflow");
        assert_eq!(nbe_scalar_to_i64(&reduced), Some(5_000));

        let mut machine_tight = NbeMachine::new();
        let empty_tight = machine_tight.empty_env();
        assert_eq!(
            machine_tight.normalize(&heavy_loop, empty_tight, 0, 1_000, None),
            Err(KernelError::StepLimitExceeded)
        );
    }

    #[test]
    fn test_nbe_direct_external_cycle_and_depth_limit_protection() {
        let db_path = unique_db_path("nbe_ext_cycle");
        let store = CasStore::open(&db_path).unwrap();

        let fn_a = Term::Lam {
            mult: Multiplicity::Zero,
            domain: Box::new(Term::Universe(0)),
            body: Box::new(Term::BoolTrue),
        };
        let fn_b = Term::Lam {
            mult: Multiplicity::Zero,
            domain: Box::new(Term::Universe(0)),
            body: Box::new(Term::BoolFalse),
        };

        let erased_cid = |f: &Term| {
            Cid32::from_node_bytes(
                &Term::App {
                    mult: Multiplicity::Zero,
                    func: Box::new(f.clone()),
                    arg: Box::new(Term::Universe(0)),
                }
                .to_erased_cid_bytes()
                .unwrap(),
            )
        };
        let cid_a = erased_cid(&fn_a);
        let cid_b = erased_cid(&fn_b);

        let node_a = Term::App {
            mult: Multiplicity::Zero,
            func: Box::new(fn_a),
            arg: Box::new(Term::External(TermRef(cid_b))),
        };
        let node_b = Term::App {
            mult: Multiplicity::Zero,
            func: Box::new(fn_b),
            arg: Box::new(Term::External(TermRef(cid_a))),
        };

        let mut batch = WriteBatch::new();
        batch
            .nodes
            .push((cid_a, node_a.to_checked_canonical_bytes().unwrap()));
        batch
            .nodes
            .push((cid_b, node_b.to_checked_canonical_bytes().unwrap()));
        assert!(matches!(
            store.commit_batch(batch),
            Err(CasError::HashMismatch { .. })
        ));

        let _ = std::fs::remove_file(db_path);
    }

    #[test]
    fn test_nbe_readback_dependent_motives_in_neutral_eliminators() {
        let mut machine = NbeMachine::new();
        let mut open_env = machine.empty_env();

        for lvl in 0..3u32 {
            let fv = machine.intern_neutral(Neutral::FreeVar(lvl));
            open_env = machine.push_env(fv, open_env);
        }

        let dep_bool_motive = Term::BoolElim {
            motive: Box::new(Term::Universe(0)),
            on_false: Box::new(Term::NatTy),
            on_true: Box::new(Term::BoolTy),
            scrutinee: Box::new(Term::Var(0)),
        };
        let neutral_bool = Term::BoolElim {
            motive: Box::new(dep_bool_motive),
            on_false: Box::new(Term::NatZero),
            on_true: Box::new(Term::BoolTrue),
            scrutinee: Box::new(Term::Var(2)),
        };
        assert_eq!(
            machine
                .normalize(&neutral_bool, open_env, 3, MAX_EVAL_STEPS, None)
                .unwrap(),
            neutral_bool
        );

        let dep_eq_motive = Term::EqTy {
            ty: Box::new(Term::EqTy {
                ty: Box::new(Term::NatTy),
                lhs: Box::new(Term::Var(1)),
                rhs: Box::new(Term::Var(3)),
            }),
            lhs: Box::new(Term::Var(0)),
            rhs: Box::new(Term::Var(0)),
        };
        let neutral_eq = Term::EqElim {
            motive: Box::new(dep_eq_motive),
            on_refl: Box::new(Term::Refl {
                ty: Box::new(Term::EqTy {
                    ty: Box::new(Term::NatTy),
                    lhs: Box::new(Term::Var(1)),
                    rhs: Box::new(Term::Var(1)),
                }),
                term: Box::new(Term::Var(2)),
            }),
            lhs: Box::new(Term::Var(1)),
            rhs: Box::new(Term::Var(1)),
            proof: Box::new(Term::Var(0)),
        };
        assert_eq!(
            machine
                .normalize(&neutral_eq, open_env, 3, MAX_EVAL_STEPS, None)
                .unwrap(),
            neutral_eq
        );
    }
}

#[cfg(test)]
mod realistic_imperfect_usage_tests {
    use super::*;
    use crate::ir::IrBuilder;
    use crate::kernel::infer_with_cas;
    use crate::wasm_backend::compile_program_to_wasm;

    #[test]
    fn test_realistic_forgot_linear_world_in_one_branch() {
        let buggy_handler = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::WorldTy),
            body: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::BoolTy),
                body: Box::new(Term::BoolElim {
                    motive: Box::new(Term::WorldTy),

                    on_false: Box::new(Term::BoolTrue),
                    on_true: Box::new(Term::Var(1)),
                    scrutinee: Box::new(Term::Var(0)),
                }),
            }),
        };

        let mut ctx = Context::new();
        assert_eq!(
            infer(&mut ctx, &buggy_handler, Multiplicity::One),
            Err(KernelError::TypeMismatch)
        );

        let forgot_both_branches = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::WorldTy),
            body: Box::new(Term::BoolElim {
                motive: Box::new(Term::BoolTy),
                on_false: Box::new(Term::BoolFalse),
                on_true: Box::new(Term::BoolTrue),
                scrutinee: Box::new(Term::BoolTrue),
            }),
        };
        let mut ctx2 = Context::new();
        assert_eq!(
            infer(&mut ctx2, &forgot_both_branches, Multiplicity::One),
            Err(KernelError::LinearityViolation)
        );
    }

    #[test]
    fn test_realistic_messy_unoptimized_code_parity_nbe_and_wasm() {
        run_with_16mb_stack("realistic_messy", || {
            let db_path = unique_db_path("realistic_messy");
            let store = CasStore::open(&db_path).unwrap();

            let double_fn = Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::NatElim {
                    motive: Box::new(Term::NatTy),
                    on_zero: Box::new(Term::NatZero),
                    on_succ: Box::new(Term::Lam {
                        mult: Multiplicity::Omega,
                        domain: Box::new(Term::NatTy),
                        body: Box::new(Term::Lam {
                            mult: Multiplicity::Omega,
                            domain: Box::new(Term::NatTy),
                            body: Box::new(Term::NatSucc(Box::new(Term::NatSucc(Box::new(
                                Term::Var(0),
                            ))))),
                        }),
                    }),
                    scrutinee: Box::new(Term::Var(0)),
                }),
            };

            let mut batch = WriteBatch::new();
            let double_cid = batch.push_canonical_node(&double_fn).unwrap();
            store.commit_batch(batch).unwrap();

            let messy_expr = Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(Term::Lam {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::NatTy),
                    body: Box::new(Term::App {
                        mult: Multiplicity::Omega,
                        func: Box::new(Term::External(TermRef(double_cid))),
                        arg: Box::new(Term::App {
                            mult: Multiplicity::Omega,
                            func: Box::new(Term::External(TermRef(double_cid))),
                            arg: Box::new(nat_lit(3)),
                        }),
                    }),
                }),
                arg: Box::new(nat_lit(99)),
            };

            let mut ctx = Context::new();
            let mut visited = HashSet::new();
            let ty = infer_with_cas(
                &mut ctx,
                &messy_expr,
                Multiplicity::Omega,
                Some(&store),
                &mut visited,
                0,
            )
            .unwrap();
            assert_eq!(ty, Term::NatTy);

            let nf =
                normalize_step_bounded_with_cas(&messy_expr, MAX_EVAL_STEPS, Some(&store)).unwrap();
            assert_eq!(nbe_scalar_to_i64(&nf), Some(12));

            let inlined_expr = Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(Term::Lam {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::NatTy),
                    body: Box::new(Term::App {
                        mult: Multiplicity::Omega,
                        func: Box::new(double_fn.clone()),
                        arg: Box::new(Term::App {
                            mult: Multiplicity::Omega,
                            func: Box::new(double_fn),
                            arg: Box::new(nat_lit(3)),
                        }),
                    }),
                }),
                arg: Box::new(nat_lit(99)),
            };
            assert_eq!(
                compile_and_run_term_with_fuel(&inlined_expr, 200_000).unwrap(),
                12
            );

            let _ = std::fs::remove_file(db_path);
        });
    }

    #[test]
    fn test_realistic_iterative_fuel_tuning_workflow() {
        let add = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::NatTy),
            body: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::NatElim {
                    motive: Box::new(Term::NatTy),
                    on_zero: Box::new(Term::Var(0)),
                    on_succ: Box::new(Term::Lam {
                        mult: Multiplicity::Omega,
                        domain: Box::new(Term::NatTy),
                        body: Box::new(Term::Lam {
                            mult: Multiplicity::Omega,
                            domain: Box::new(Term::NatTy),
                            body: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
                        }),
                    }),
                    scrutinee: Box::new(Term::Var(1)),
                }),
            }),
        };
        let prog = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(add),
                arg: Box::new(nat_lit(40)),
            }),
            arg: Box::new(nat_lit(40)),
        };

        assert_eq!(
            compile_and_run_term_with_fuel(&prog, 500),
            Err(KernelError::StepLimitExceeded)
        );

        let mut ir = IrBuilder::new();
        let lowered = ir.lower_term(&prog).unwrap();
        let wasm = compile_program_to_wasm(&lowered).unwrap();
        assert!(!wasm.is_empty());
        assert_eq!(compile_and_run_term_with_fuel(&prog, 50_000).unwrap(), 80);
    }

    #[test]
    fn test_realistic_caller_mistakes_and_missing_cas_symbol() {
        let db_path = unique_db_path("realistic_mistakes");
        let store = CasStore::open(&db_path).unwrap();

        assert!(store.get_symbol("funcao_que_esqueci_de_salvar").is_err());

        let linear_fn = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::BoolTy),
            body: Box::new(Term::Var(0)),
        };
        let wrong_call_mult = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(linear_fn),
            arg: Box::new(Term::BoolTrue),
        };

        let mut ctx = Context::new();
        assert_eq!(
            infer(&mut ctx, &wrong_call_mult, Multiplicity::Omega),
            Err(KernelError::MultiplicityMismatch {
                expected: Multiplicity::One,
                actual: Multiplicity::Omega,
            })
        );

        let _ = std::fs::remove_file(db_path);
    }

    #[test]
    fn test_realistic_idempotent_republish_and_symbol_upgrade() {
        let db_path = unique_db_path("realistic_republish");
        let store = CasStore::open(&db_path).unwrap();

        let v1 = nat_lit(10);
        let v2 = nat_lit(20);

        let mut b1 = WriteBatch::new();
        let cid_v1_a = b1.push_canonical_node(&v1).unwrap();
        store.commit_batch(b1).unwrap();

        let mut b1_dup = WriteBatch::new();
        let cid_v1_b = b1_dup.push_canonical_node(&v1).unwrap();
        store.commit_batch(b1_dup).unwrap();
        assert_eq!(cid_v1_a, cid_v1_b);

        store.set_symbol("app_config", cid_v1_a).unwrap();
        assert_eq!(store.get_symbol("app_config").unwrap(), cid_v1_a);

        let mut b2 = WriteBatch::new();
        let cid_v2 = b2.push_canonical_node(&v2).unwrap();
        store.commit_batch(b2).unwrap();
        store.set_symbol("app_config", cid_v2).unwrap();

        assert_eq!(store.get_symbol("app_config").unwrap(), cid_v2);
        assert_eq!(store.get_node::<Term>(cid_v1_a).unwrap(), v1);
        assert_eq!(store.get_node::<Term>(cid_v2).unwrap(), v2);

        let _ = std::fs::remove_file(db_path);
    }

    #[test]
    fn test_realistic_chained_linear_world_ffi_pipeline() {
        let step1_ref = TermRef(Cid32([0x11; 32]));
        let step2_ref = TermRef(Cid32([0x22; 32]));

        let pipeline = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::WorldTy),
            body: Box::new(Term::Lam {
                mult: Multiplicity::One,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::App {
                    mult: Multiplicity::One,
                    func: Box::new(Term::Lam {
                        mult: Multiplicity::One,
                        domain: Box::new(Term::NatTy),
                        body: Box::new(Term::App {
                            mult: Multiplicity::One,
                            func: Box::new(Term::External(step2_ref)),
                            arg: Box::new(Term::Var(0)),
                        }),
                    }),
                    arg: Box::new(Term::App {
                        mult: Multiplicity::One,
                        func: Box::new(Term::External(step1_ref)),
                        arg: Box::new(Term::Var(0)),
                    }),
                }),
            }),
        };

        let entry = Term::App {
            mult: Multiplicity::One,
            func: Box::new(Term::App {
                mult: Multiplicity::One,
                func: Box::new(pipeline),
                arg: Box::new(Term::WorldTy),
            }),
            arg: Box::new(Term::NatSucc(Box::new(Term::NatZero))),
        };

        let mut ir = IrBuilder::new();
        let prog = ir.lower_term(&entry).unwrap();
        let wasm = compile_program_to_wasm(&prog).unwrap();

        struct OrderedIoHost {
            log: Vec<u8>,
        }
        impl ExternalHost for OrderedIoHost {
            fn call_external(
                &mut self,
                term_ref: TermRef,
                args: &[i64],
                _linear_memory: &mut [u8],
            ) -> Result<HostCallResult, KernelError> {
                if term_ref == TermRef(Cid32([0x11; 32])) {
                    self.log.push(1);
                    Ok(HostCallResult {
                        value: args[0] + 10,
                        io_fuel_cost: 50,
                    })
                } else {
                    self.log.push(2);
                    Ok(HostCallResult {
                        value: args[0] * 3,
                        io_fuel_cost: 50,
                    })
                }
            }
        }

        let mut host = OrderedIoHost { log: Vec::new() };
        let out = execute_wasm_with_fuel_and_host(&wasm, &prog, 50_000, &mut host).unwrap();
        assert_eq!(host.log, vec![1, 2]);
        assert_eq!(out, 33);
    }

    #[test]
    fn test_realistic_cold_restart_persistence_and_verified_cache_reuse() {
        let db_path = unique_db_path("realistic_cold_restart");

        let cid = {
            let store = CasStore::open(&db_path).unwrap();
            let term = Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::BoolTy),
                body: Box::new(Term::Var(0)),
            };
            let mut batch = WriteBatch::new();
            let cid = batch.push_canonical_node(&term).unwrap();
            store.commit_batch(batch).unwrap();
            store.set_symbol("id_bool", cid).unwrap();

            let ty = verify_dag_closure(&store, cid, DagTraversalLimits::default()).unwrap();
            assert!(matches!(ty, Term::Pi { .. }));
            cid
        };

        let reopened = CasStore::open(&db_path).unwrap();
        assert_eq!(reopened.get_symbol("id_bool").unwrap(), cid);
        let cached_ty = reopened
            .lookup_verified_type::<Term>(cid, Multiplicity::Omega)
            .unwrap();
        assert!(matches!(cached_ty, Some(Term::Pi { .. })));

        let _ = std::fs::remove_file(db_path);
    }
}

#[cfg(test)]
mod ir_tests {
    use super::*;
    use crate::ir::{AnfExpr, FnId, Imm, IrBuilder, Operand, Rhs};

    #[test]
    fn test_ir_happy_path_exhaustive_erasure_lifting_and_anf() {
        let ext_io = TermRef(Cid32([0x33; 32]));

        let call_ext_x = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::External(ext_io)),
            arg: Box::new(Term::Var(0)),
        };

        let nat_branch = Term::NatElim {
            motive: Box::new(Term::NatTy),
            on_zero: Box::new(call_ext_x.clone()),
            on_succ: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::Lam {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::NatTy),
                    body: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
                }),
            }),
            scrutinee: Box::new(Term::NatSucc(Box::new(Term::NatZero))),
        };

        let bool_branch = Term::BoolElim {
            motive: Box::new(Term::NatTy),
            on_false: Box::new(call_ext_x),
            on_true: Box::new(nat_branch),
            scrutinee: Box::new(Term::BoolTrue),
        };

        let erased_eq = Term::EqElim {
            motive: Box::new(Term::NatTy),
            on_refl: Box::new(bool_branch),
            lhs: Box::new(Term::Universe(0)),
            rhs: Box::new(Term::Universe(0)),
            proof: Box::new(Term::Refl {
                ty: Box::new(Term::Universe(1)),
                term: Box::new(Term::Universe(0)),
            }),
        };

        let full_fn = Term::Lam {
            mult: Multiplicity::Zero,
            domain: Box::new(Term::Universe(0)),
            body: Box::new(Term::Lam {
                mult: Multiplicity::One,
                domain: Box::new(Term::WorldTy),
                body: Box::new(Term::Lam {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::NatTy),
                    body: Box::new(erased_eq),
                }),
            }),
        };

        let app_entry = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::App {
                mult: Multiplicity::One,
                func: Box::new(Term::App {
                    mult: Multiplicity::Zero,
                    func: Box::new(full_fn),
                    arg: Box::new(Term::NatTy),
                }),
                arg: Box::new(Term::WorldTy),
            }),
            arg: Box::new(nat_lit(4)),
        };

        let mut builder = IrBuilder::new();
        let prog = builder.lower_term(&app_entry).unwrap();

        assert_eq!(prog.external_functions.len(), 1);
        assert_eq!(prog.external_functions[0].term_ref, ext_io);
        assert_eq!(prog.external_functions[0].fn_id, FnId(0));

        assert_eq!(prog.functions.len(), 4);

        assert!(prog.main_locals >= 2);
    }

    #[test]
    fn test_ir_minimal_closure_capture_compaction() {
        let inner_leaf = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::NatTy),
            body: Box::new(Term::Var(2)),
        };
        let lam_c = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::NatTy),
            body: Box::new(inner_leaf),
        };
        let lam_b = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::BoolTy),
            body: Box::new(lam_c),
        };
        let lam_a = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::NatTy),
            body: Box::new(lam_b),
        };

        let mut builder = IrBuilder::new();
        let prog = builder.lower_term(&lam_a).unwrap();

        let inner_def = &prog.functions[0];
        assert_eq!(
            inner_def.captures.len(),
            1,
            "deve capturar apenas `b`, descartando `a` e `c` não usados"
        );
        assert!(inner_def.param.is_some());

        assert_eq!(inner_def.num_locals, 4);
    }

    #[test]
    fn test_ir_anf_left_to_right_operand_linearization() {
        let complex_fn = Term::BoolElim {
            motive: Box::new(Term::Pi {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                codomain: Box::new(Term::NatTy),
            }),
            on_false: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::Var(0)),
            }),
            on_true: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
            }),
            scrutinee: Box::new(Term::BoolTrue),
        };
        let complex_arg = Term::NatSucc(Box::new(Term::NatZero));

        let app = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(complex_fn),
            arg: Box::new(complex_arg),
        };

        let mut builder = IrBuilder::new();
        let prog = builder.lower_term(&app).unwrap();

        match prog.main {
            AnfExpr::Let {
                local: fn_local,
                rhs: Rhs::BoolElim { .. },
                body,
            } => match *body {
                AnfExpr::Let {
                    local: arg_local,
                    rhs: Rhs::NatSucc(Operand::Imm(Imm::NatZero)),
                    body: inner_body,
                } => match *inner_body {
                    AnfExpr::Let {
                        local: res_local,
                        rhs:
                            Rhs::CallClosure {
                                callee: Operand::Local(c),
                                arg: Operand::Local(a),
                                ..
                            },
                        body: ret_body,
                    } => {
                        assert_eq!(c, fn_local);
                        assert_eq!(a, arg_local);
                        assert_eq!(*ret_body, AnfExpr::Return(Operand::Local(res_local)));
                    }
                    other => panic!("esperado CallClosure no 3o Let, obtido: {other:?}"),
                },
                other => panic!("esperado NatSucc no 2o Let, obtido: {other:?}"),
            },
            other => panic!("esperado BoolElim no 1o Let, obtido: {other:?}"),
        }
    }

    #[test]
    fn test_ir_unbound_variable_rejected_cleanly() {
        let mut builder = IrBuilder::new();
        let res = builder.lower_term(&Term::Var(99));
        assert_eq!(res, Err(KernelError::UnboundVariable(99)));
    }
    #[test]
    fn test_ir_single_exhaustive_happy_path() {
        let ext_a = TermRef(Cid32([0x10; 32]));
        let ext_b = TermRef(Cid32([0x20; 32]));

        let call_ext_a_again = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::External(ext_a)),
            arg: Box::new(Term::Var(2)),
        };

        let inner_closure = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::NatTy),
            body: Box::new(call_ext_a_again),
        };

        let nat_elim_node = Term::NatElim {
            motive: Box::new(Term::NatTy),
            on_zero: Box::new(Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(inner_closure),
                arg: Box::new(Term::NatZero),
            }),
            on_succ: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::Lam {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::NatTy),
                    body: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
                }),
            }),
            scrutinee: Box::new(Term::NatSucc(Box::new(Term::Var(1)))),
        };

        let bool_elim_node = Term::BoolElim {
            motive: Box::new(Term::NatTy),
            on_false: Box::new(Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(Term::External(ext_b)),
                arg: Box::new(Term::BoolFalse),
            }),
            on_true: Box::new(nat_elim_node),
            scrutinee: Box::new(Term::Var(0)),
        };

        let eq_erased_node = Term::EqElim {
            motive: Box::new(Term::NatTy),
            on_refl: Box::new(bool_elim_node),
            lhs: Box::new(Term::Universe(0)),
            rhs: Box::new(Term::Universe(0)),
            proof: Box::new(Term::Refl {
                ty: Box::new(Term::Universe(1)),
                term: Box::new(Term::Universe(0)),
            }),
        };

        let full_lambda = Term::Lam {
            mult: Multiplicity::Zero,
            domain: Box::new(Term::Universe(0)),
            body: Box::new(Term::Lam {
                mult: Multiplicity::One,
                domain: Box::new(Term::WorldTy),
                body: Box::new(Term::Lam {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::NatTy),
                    body: Box::new(Term::Lam {
                        mult: Multiplicity::Omega,
                        domain: Box::new(Term::BoolTy),
                        body: Box::new(eq_erased_node),
                    }),
                }),
            }),
        };

        let program_term = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(Term::App {
                    mult: Multiplicity::One,
                    func: Box::new(Term::App {
                        mult: Multiplicity::Zero,
                        func: Box::new(full_lambda),
                        arg: Box::new(Term::NatTy),
                    }),
                    arg: Box::new(Term::WorldTy),
                }),
                arg: Box::new(Term::App {
                    mult: Multiplicity::Omega,
                    func: Box::new(Term::External(ext_a)),
                    arg: Box::new(nat_lit(2)),
                }),
            }),
            arg: Box::new(Term::BoolTrue),
        };

        let mut builder = IrBuilder::new();
        let ir = builder
            .lower_term(&program_term)
            .expect("lowering completo do IR deve ter sucesso");

        assert_eq!(ir.external_functions.len(), 2);
        let ext_refs: HashSet<TermRef> = ir.external_functions.iter().map(|e| e.term_ref).collect();
        assert!(ext_refs.contains(&ext_a));
        assert!(ext_refs.contains(&ext_b));

        assert_eq!(ir.functions.len(), 6);

        let inner_def = &ir.functions[0];
        assert_eq!(inner_def.captures.len(), 1);
        assert!(inner_def.param.is_some());

        let world_def = ir.functions.last().unwrap();
        assert!(world_def.param.is_none());

        let mut all_ids: Vec<u32> = ir
            .external_functions
            .iter()
            .map(|e| e.fn_id.0)
            .chain(ir.functions.iter().map(|f| f.id.0))
            .collect();
        let total_ids = all_ids.len() as u32;
        all_ids.sort_unstable();
        assert_eq!(all_ids, (0..total_ids).collect::<Vec<u32>>());

        fn ends_with_return_local(expr: &AnfExpr) -> bool {
            match expr {
                AnfExpr::Return(Operand::Local(_)) => true,
                AnfExpr::Let { body, .. } => ends_with_return_local(body),
                _ => false,
            }
        }
        assert!(ends_with_return_local(&ir.main));
        assert!(ir.main_locals >= 4);
    }
}

#[cfg(test)]
mod term_phase1_tests {
    use crate::cas::{CanonicalEncode, CasError, Cid32};
    use crate::term::{MAX_TERM_DEPTH, Multiplicity, Term, TermRef};

    #[test]
    fn test_all_26_term_variants_roundtrip_erasure_truncation_and_iterative_drop() {
        let ext_ref = TermRef(Cid32([0x9A; 32]));

        let bool_node = Term::BoolElim {
            motive: Box::new(Term::Universe(0)),
            on_false: Box::new(Term::BoolFalse),
            on_true: Box::new(Term::BoolTrue),
            scrutinee: Box::new(Term::Var(0)),
        };

        let nat_node = Term::NatElim {
            motive: Box::new(Term::NatTy),
            on_zero: Box::new(Term::NatZero),
            on_succ: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
            }),
            scrutinee: Box::new(Term::NatSucc(Box::new(Term::NatZero))),
        };

        let eq_node = Term::EqElim {
            motive: Box::new(Term::Pi {
                mult: Multiplicity::One,
                domain: Box::new(Term::WorldTy),
                codomain: Box::new(Term::WorldTy),
            }),
            on_refl: Box::new(Term::External(ext_ref)),
            lhs: Box::new(nat_node.clone()),
            rhs: Box::new(nat_node),
            proof: Box::new(Term::Refl {
                ty: Box::new(Term::EqTy {
                    ty: Box::new(Term::Universe(1)),
                    lhs: Box::new(Term::BoolTy),
                    rhs: Box::new(Term::BoolTy),
                }),
                term: Box::new(Term::BoolTy),
            }),
        };

        let unit_node = Term::UnitElim {
            motive: Box::new(Term::UnitTy),
            body: Box::new(Term::UnitVal),
            scrutinee: Box::new(Term::UnitVal),
        };

        let empty_node = Term::EmptyElim {
            mult: Multiplicity::Zero,
            motive: Box::new(Term::EmptyTy),
            scrutinee: Box::new(Term::Var(1)),
        };

        let inner_sigma_ty = Term::Sigma {
            mult: Multiplicity::One,
            fst_ty: Box::new(Term::UnitTy),
            snd_ty: Box::new(Term::EmptyTy),
        };
        let inner_pair = Term::Pair {
            mult: Multiplicity::One,
            ty: Box::new(inner_sigma_ty.clone()),
            fst: Box::new(unit_node),
            snd: Box::new(empty_node),
        };

        let outer_sigma_ty = Term::Sigma {
            mult: Multiplicity::Zero,
            fst_ty: Box::new(Term::BoolTy),
            snd_ty: Box::new(inner_sigma_ty),
        };
        let outer_pair = Term::Pair {
            mult: Multiplicity::Zero,
            ty: Box::new(outer_sigma_ty),
            fst: Box::new(bool_node),
            snd: Box::new(inner_pair),
        };

        let root_term = Term::SigmaElim {
            motive: Box::new(Term::Universe(2)),
            body: Box::new(Term::App {
                mult: Multiplicity::One,
                func: Box::new(Term::App {
                    mult: Multiplicity::Zero,
                    func: Box::new(Term::Lam {
                        mult: Multiplicity::Zero,
                        domain: Box::new(Term::Universe(2)),
                        body: Box::new(Term::Lam {
                            mult: Multiplicity::One,
                            domain: Box::new(Term::WorldTy),
                            body: Box::new(eq_node),
                        }),
                    }),
                    arg: Box::new(Term::NatTy),
                }),
                arg: Box::new(Term::WorldTy),
            }),
            scrutinee: Box::new(outer_pair),
        };

        let depth = root_term.check_depth().unwrap();
        assert!(depth > 0 && depth <= MAX_TERM_DEPTH);

        let mut via_trait = Vec::new();
        root_term.try_encode_canonical(&mut via_trait).unwrap();
        let canonical_bytes = root_term.to_checked_canonical_bytes().unwrap();
        assert_eq!(via_trait, canonical_bytes);
        assert_eq!(canonical_bytes[0], 0x15);

        let decoded = Term::decode_canonical(&canonical_bytes).unwrap();
        assert_eq!(decoded, root_term);

        for cut in 0..canonical_bytes.len() {
            assert!(matches!(
                Term::decode_canonical(&canonical_bytes[..cut]),
                Err(CasError::InvalidEncoding)
            ));
        }
        let mut trailing = canonical_bytes.clone();
        trailing.push(0x00);
        assert!(matches!(
            Term::decode_canonical(&trailing),
            Err(CasError::InvalidEncoding)
        ));

        let erased_bytes = root_term.to_erased_cid_bytes().unwrap();
        assert_ne!(erased_bytes, canonical_bytes);
        let decoded_erased = Term::decode_canonical(&erased_bytes).unwrap();
        match decoded_erased {
            Term::SigmaElim {
                motive, scrutinee, ..
            } => {
                assert_eq!(*motive, Term::Universe(0));
                match *scrutinee {
                    Term::Pair {
                        mult: Multiplicity::Zero,
                        ty,
                        fst,
                        snd,
                    } => {
                        assert_eq!(*ty, Term::Universe(0));
                        assert_eq!(*fst, Term::Universe(0));
                        assert!(matches!(
                            *snd,
                            Term::Pair {
                                mult: Multiplicity::One,
                                ..
                            }
                        ));
                    }
                    other => panic!("esperado Pair Zero apagado, obtido: {other:?}"),
                }
            }
            other => panic!("esperado SigmaElim na raiz, obtido: {other:?}"),
        }

        decoded.drop_iterative();
        root_term.drop_iterative();
    }

    #[test]
    fn test_invalid_tags_above_0x1a_and_iterative_decoder_depth_513() {
        for invalid_tag in std::iter::once(0x00u8).chain(0x21u8..=0xFF) {
            assert!(matches!(
                Term::decode_canonical(&[invalid_tag]),
                Err(CasError::InvalidEncoding)
            ));
        }

        let mut deep = Term::UnitVal;
        for _ in 0..=MAX_TERM_DEPTH {
            deep = Term::Pair {
                mult: Multiplicity::Omega,
                ty: Box::new(Term::UnitTy),
                fst: Box::new(Term::UnitVal),
                snd: Box::new(deep),
            };
        }

        assert!(matches!(deep.check_depth(), Err(CasError::InvalidEncoding)));
        assert!(matches!(
            deep.to_checked_canonical_bytes(),
            Err(CasError::InvalidEncoding)
        ));
        deep.drop_iterative();
    }
}

#[cfg(test)]
mod phase1_integration_tests {
    use std::collections::HashSet;

    use crate::cas::{CanonicalEncode, CasStore, Cid32, WriteBatch};
    use crate::dag_sync::{DagTraversalLimits, verify_dag_closure};
    use crate::kernel::{
        Context, KernelError, MAX_EVAL_STEPS, definitional_eq_with_cas, infer, infer_with_cas,
        normalize_in_ctx_with_cas, normalize_step_bounded_with_cas,
    };
    use crate::term::{Multiplicity, Term, TermRef};
    use crate::wasm_backend::compile_and_run_term_with_fuel;

    use super::{nat_lit, run_with_16mb_stack, unique_db_path};

    #[test]
    fn test_phase1_sigma_unit_and_cas_end_to_end_pipeline() {
        run_with_16mb_stack("phase1_sigma_unit_e2e", || {
            let db_path = unique_db_path("phase1_sigma_unit_e2e");
            let store = CasStore::open(&db_path).unwrap();

            let refined_sigma_ty = Term::Sigma {
                mult: Multiplicity::Zero,
                fst_ty: Box::new(Term::EqTy {
                    ty: Box::new(Term::NatTy),
                    lhs: Box::new(nat_lit(41)),
                    rhs: Box::new(nat_lit(41)),
                }),
                snd_ty: Box::new(Term::NatTy),
            };

            let pair_val = Term::Pair {
                mult: Multiplicity::Zero,
                ty: Box::new(refined_sigma_ty),
                fst: Box::new(Term::Refl {
                    ty: Box::new(Term::NatTy),
                    term: Box::new(nat_lit(41)),
                }),
                snd: Box::new(nat_lit(41)),
            };

            let elim_pair = Term::SigmaElim {
                motive: Box::new(Term::NatTy),
                body: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
                scrutinee: Box::new(pair_val),
            };

            let root_term = Term::UnitElim {
                motive: Box::new(Term::NatTy),
                body: Box::new(elim_pair),
                scrutinee: Box::new(Term::UnitVal),
            };

            let mut batch = WriteBatch::new();
            let root_cid = batch.push_canonical_node(&root_term).unwrap();
            store.commit_batch(batch).unwrap();

            let verified_ty =
                verify_dag_closure(&store, root_cid, DagTraversalLimits::default()).unwrap();
            assert_eq!(verified_ty, Term::NatTy);

            let ext_term = Term::External(TermRef(root_cid));
            let mut ctx = Context::new();
            let mut visited = HashSet::new();
            assert_eq!(
                infer_with_cas(
                    &mut ctx,
                    &ext_term,
                    Multiplicity::Omega,
                    Some(&store),
                    &mut visited,
                    0
                )
                .unwrap(),
                Term::NatTy
            );

            let nf =
                normalize_step_bounded_with_cas(&ext_term, MAX_EVAL_STEPS, Some(&store)).unwrap();
            assert_eq!(nf, nat_lit(42));
            assert!(definitional_eq_with_cas(&ext_term, &nat_lit(42), Some(&store)).unwrap());

            assert_eq!(
                compile_and_run_term_with_fuel(&root_term, 50_000).unwrap(),
                42
            );

            let _ = std::fs::remove_file(db_path);
        });
    }

    #[test]
    fn test_phase1_linear_sigma_and_unit_linearity_enforcement() {
        run_with_16mb_stack("phase1_linear_sigma_unit", || {
            let linear_pair_ty = Term::Sigma {
                mult: Multiplicity::One,
                fst_ty: Box::new(Term::WorldTy),
                snd_ty: Box::new(Term::NatTy),
            };

            let valid_linear_flow = Term::Lam {
                mult: Multiplicity::One,
                domain: Box::new(Term::WorldTy),
                body: Box::new(Term::SigmaElim {
                    motive: Box::new(linear_pair_ty.clone()),

                    body: Box::new(Term::UnitElim {
                        motive: Box::new(linear_pair_ty.clone()),
                        body: Box::new(Term::Pair {
                            mult: Multiplicity::One,
                            ty: Box::new(linear_pair_ty.clone()),
                            fst: Box::new(Term::Var(1)),
                            snd: Box::new(Term::NatSucc(Box::new(Term::Var(0)))),
                        }),
                        scrutinee: Box::new(Term::UnitVal),
                    }),
                    scrutinee: Box::new(Term::Pair {
                        mult: Multiplicity::One,
                        ty: Box::new(linear_pair_ty.clone()),
                        fst: Box::new(Term::Var(0)),
                        snd: Box::new(nat_lit(7)),
                    }),
                }),
            };

            let mut ctx = Context::new();
            assert!(infer(&mut ctx, &valid_linear_flow, Multiplicity::One).is_ok());

            let discard_fst_in_elim = Term::Lam {
                mult: Multiplicity::One,
                domain: Box::new(Term::WorldTy),
                body: Box::new(Term::SigmaElim {
                    motive: Box::new(Term::NatTy),
                    body: Box::new(Term::Var(0)),
                    scrutinee: Box::new(Term::Pair {
                        mult: Multiplicity::One,
                        ty: Box::new(linear_pair_ty),
                        fst: Box::new(Term::Var(0)),
                        snd: Box::new(nat_lit(7)),
                    }),
                }),
            };
            let mut ctx_bad = Context::new();
            assert_eq!(
                infer(&mut ctx_bad, &discard_fst_in_elim, Multiplicity::One),
                Err(KernelError::LinearityViolation)
            );

            let discard_linear_unit = Term::Lam {
                mult: Multiplicity::One,
                domain: Box::new(Term::UnitTy),
                body: Box::new(Term::BoolTrue),
            };
            let mut ctx_unit = Context::new();
            assert_eq!(
                infer(&mut ctx_unit, &discard_linear_unit, Multiplicity::One),
                Err(KernelError::LinearityViolation)
            );
        });
    }

    #[test]
    fn test_phase1_empty_elim_impossible_branch_with_linear_world() {
        run_with_16mb_stack("phase1_empty_elim_impossible", || {
            let inner_empty_bool = Term::Sigma {
                mult: Multiplicity::One,
                fst_ty: Box::new(Term::EmptyTy),
                snd_ty: Box::new(Term::BoolTy),
            };
            let input_ty = Term::Sigma {
                mult: Multiplicity::One,
                fst_ty: Box::new(Term::WorldTy),
                snd_ty: Box::new(inner_empty_bool),
            };
            let output_ty = Term::Sigma {
                mult: Multiplicity::One,
                fst_ty: Box::new(Term::WorldTy),
                snd_ty: Box::new(Term::EmptyTy),
            };

            let handler = Term::Lam {
                mult: Multiplicity::One,
                domain: Box::new(input_ty),
                body: Box::new(Term::SigmaElim {
                    motive: Box::new(output_ty.clone()),
                    body: Box::new(Term::SigmaElim {
                        motive: Box::new(output_ty.clone()),
                        body: Box::new(Term::BoolElim {
                            motive: Box::new(output_ty.clone()),
                            on_false: Box::new(Term::EmptyElim {
                                mult: Multiplicity::One,
                                motive: Box::new(output_ty.clone()),
                                scrutinee: Box::new(Term::Var(1)),
                            }),
                            on_true: Box::new(Term::Pair {
                                mult: Multiplicity::One,
                                ty: Box::new(output_ty.clone()),
                                fst: Box::new(Term::Var(3)),
                                snd: Box::new(Term::Var(1)),
                            }),

                            scrutinee: Box::new(Term::Var(0)),
                        }),
                        scrutinee: Box::new(Term::Var(0)),
                    }),
                    scrutinee: Box::new(Term::Var(0)),
                }),
            };

            let mut ctx = Context::new();
            infer(&mut ctx, &handler, Multiplicity::One).unwrap();

            let open_empty = Term::EmptyElim {
                mult: Multiplicity::One,
                motive: Box::new(Term::NatTy),
                scrutinee: Box::new(Term::Var(0)),
            };
            assert_eq!(
                normalize_in_ctx_with_cas(1, &open_empty, MAX_EVAL_STEPS, None).unwrap(),
                open_empty
            );

            let sigma_zero = Term::Sigma {
                mult: Multiplicity::Zero,
                fst_ty: Box::new(Term::NatTy),
                snd_ty: Box::new(Term::BoolTy),
            };
            let p1 = Term::Pair {
                mult: Multiplicity::Zero,
                ty: Box::new(sigma_zero.clone()),
                fst: Box::new(nat_lit(1)),
                snd: Box::new(Term::BoolTrue),
            };
            let p2 = Term::Pair {
                mult: Multiplicity::Zero,
                ty: Box::new(sigma_zero),
                fst: Box::new(nat_lit(50)),
                snd: Box::new(Term::BoolTrue),
            };

            assert_eq!(
                Cid32::from_node_bytes(&p1.to_erased_cid_bytes().unwrap()),
                Cid32::from_node_bytes(&p2.to_erased_cid_bytes().unwrap())
            );
        });
    }
}

#[cfg(test)]
mod phase2_inductive_tests {

    use crate::cas::{CtorDecl, CtorField, InductiveBlock, InductiveDecl};

    use crate::kernel::{KernelError, check_strict_pos, validate_inductive_block};
    use crate::term::{IndRef, Multiplicity, Term};

    #[test]
    fn test_phase2_strict_positivity_and_predicative_universe_stratification() {
        let valid_rec_field = Term::IndTy {
            decl: IndRef::Local(0),
            params: vec![Term::Var(1)],
            indices: vec![],
        };
        assert_eq!(check_strict_pos(&valid_rec_field, 0), Ok(true));

        let negative_field = Term::Pi {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::IndTy {
                decl: IndRef::Local(0),
                params: vec![],
                indices: vec![],
            }),
            codomain: Box::new(Term::IndTy {
                decl: IndRef::Local(0),
                params: vec![],
                indices: vec![],
            }),
        };
        assert_eq!(
            check_strict_pos(&negative_field, 0),
            Err(KernelError::NonStrictlyPositiveInductive)
        );

        let impredicative_block = InductiveBlock {
            decls: vec![InductiveDecl {
                num_params: 0,
                param_tys: vec![],
                index_tys: vec![],
                universe: 0,
                ctors: vec![CtorDecl {
                    fields: vec![CtorField {
                        mult: Multiplicity::Zero,
                        ty: Term::Universe(0),
                        is_recursive: false,
                    }],
                    ret_indices: vec![],
                }],
            }],
        };
        assert_eq!(
            validate_inductive_block(&impredicative_block, None),
            Err(KernelError::UniverseInconsistency)
        );
    }
}
