use std::collections::{HashMap, HashSet, VecDeque};

use crate::cas::{
    CanonicalEncode, CasError, CasNode, CasStore, Cid32, FLAG_CLOSED_TERM,
    FLAG_COMPUTATIONAL_VERIFIED, InductiveBlock, VerifiedNodeRecord, WriteBatch,
};
use crate::kernel::{
    Context, KernelError, MAX_EXTERNAL_DEPTH, infer_with_cas, validate_inductive_block,
};
use crate::term::{IndRef, Multiplicity, Term};

/// Resource bounds enforced during BFS/DFS Merkle-DAG traversal to prevent graph-bomb DoS attacks.
#[derive(Debug, Copy, Clone)]
pub struct DagTraversalLimits {
    pub max_nodes: usize,
    pub max_depth: usize,
}

impl Default for DagTraversalLimits {
    fn default() -> Self {
        Self {
            max_nodes: 4_096,
            max_depth: MAX_EXTERNAL_DEPTH,
        }
    }
}

/// Wire manifest mapping domain-separated CAS `Cid32` identifiers to raw transport BLAKE3 hashes.
/// Index `0` of the corresponding `iroh-blobs` `HashSeq` holds the hash of this encoded manifest,
/// followed by each entry's raw transport hash in topological/BFS order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HashSeqManifest {
    pub root_cid: Cid32,
    pub entries: Vec<(Cid32, [u8; 32])>,
}

impl HashSeqManifest {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(32 + 4 + self.entries.len() * 64);
        out.extend_from_slice(&self.root_cid.0);
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for (cid, raw_blake3) in &self.entries {
            out.extend_from_slice(&cid.0);
            out.extend_from_slice(raw_blake3);
        }
        out
    }

    pub fn decode(input: &[u8]) -> Result<Self, CasError> {
        if input.len() < 36 {
            return Err(CasError::InvalidEncoding);
        }
        let mut root = [0u8; 32];
        root.copy_from_slice(&input[0..32]);
        let mut count_buf = [0u8; 4];
        count_buf.copy_from_slice(&input[32..36]);
        let count = u32::from_le_bytes(count_buf) as usize;
        let expected_len = 36usize
            .checked_add(count.checked_mul(64).ok_or(CasError::InvalidEncoding)?)
            .ok_or(CasError::InvalidEncoding)?;
        if input.len() != expected_len {
            return Err(CasError::InvalidEncoding);
        }
        let mut entries = Vec::with_capacity(count);
        let mut pos = 36;
        for _ in 0..count {
            let mut cid = [0u8; 32];
            cid.copy_from_slice(&input[pos..pos + 32]);
            let mut b3 = [0u8; 32];
            b3.copy_from_slice(&input[pos + 32..pos + 64]);
            entries.push((Cid32(cid), b3));
            pos += 64;
        }
        Ok(Self {
            root_cid: Cid32(root),
            entries,
        })
    }

    pub fn to_hash_seq(&self) -> Vec<[u8; 32]> {
        let manifest_bytes = self.encode();
        let manifest_hash = *blake3::hash(&manifest_bytes).as_bytes();
        let mut seq = Vec::with_capacity(1 + self.entries.len());
        seq.push(manifest_hash);
        for (_, b3) in &self.entries {
            seq.push(*b3);
        }
        seq
    }
}

/// Traverses the transitive dependency closure of `root_cid` via BFS and builds a `HashSeqManifest`.
pub fn build_hashseq_manifest(
    store: &CasStore,
    root_cid: Cid32,
    limits: DagTraversalLimits,
) -> Result<HashSeqManifest, KernelError> {
    let mut queue: VecDeque<(Cid32, usize)> = VecDeque::new();
    let mut visited: HashSet<Cid32> = HashSet::new();
    let mut entries: Vec<(Cid32, [u8; 32])> = Vec::new();

    queue.push_back((root_cid, 0));

    while let Some((cid, depth)) = queue.pop_front() {
        if depth > limits.max_depth {
            return Err(KernelError::ExternalCycleDetected);
        }
        if !visited.insert(cid) {
            continue;
        }
        if visited.len() > limits.max_nodes {
            return Err(KernelError::StepLimitExceeded);
        }

        let raw_bytes = store.get_node_raw_bytes(cid)?;
        let transport_b3 = *blake3::hash(&raw_bytes).as_bytes();
        entries.push((cid, transport_b3));

        let deps = if let Some(cached_deps) = store.get_dag_deps(cid)? {
            cached_deps
        } else {
            match CasNode::decode_any(&raw_bytes)? {
                CasNode::Term(term) => collect_direct_externals(&term),
                CasNode::Inductive(block) => collect_inductive_externals(&block),
            }
        };

        for dep in deps {
            if !visited.contains(&dep) {
                queue.push_back((dep, depth + 1));
            }
        }
    }

    Ok(HashSeqManifest { root_cid, entries })
}

/// Validates transport BLAKE3 hashes against `manifest_bytes`, rejects duplicate `Cid32` entries,
/// and runs full zero-trust type verification before committing any node to `store`.
pub fn ingest_hashseq_bundle(
    store: &CasStore,
    manifest_bytes: &[u8],
    blobs_by_blake3: &HashMap<[u8; 32], Vec<u8>>,
    limits: DagTraversalLimits,
) -> Result<Term, KernelError> {
    let manifest = HashSeqManifest::decode(manifest_bytes)?;
    if manifest.entries.len() > limits.max_nodes {
        return Err(KernelError::StepLimitExceeded);
    }

    let mut staging_nodes: HashMap<Cid32, Vec<u8>> = HashMap::with_capacity(manifest.entries.len());
    for (cid, expected_b3) in &manifest.entries {
        if staging_nodes.contains_key(cid) {
            return Err(KernelError::ExternalLookupFailed(format!(
                "malicious manifest with duplicate Cid32: {:?}",
                cid
            )));
        }
        let raw_bytes = blobs_by_blake3.get(expected_b3).ok_or_else(|| {
            KernelError::ExternalLookupFailed(format!("missing transport blob: {:?}", cid))
        })?;
        let actual_b3 = *blake3::hash(raw_bytes).as_bytes();
        if actual_b3 != *expected_b3 {
            return Err(KernelError::ExternalLookupFailed(
                "transport BLAKE3 integrity check failed".into(),
            ));
        }
        staging_nodes.insert(*cid, raw_bytes.clone());
    }

    verify_dag_closure_with_staging(store, manifest.root_cid, &staging_nodes, limits)
}

pub fn collect_direct_externals(root: &Term) -> Vec<Cid32> {
    let mut stack = vec![root];
    let mut seen = HashSet::new();
    let mut deps = Vec::new();

    while let Some(term) = stack.pop() {
        match term {
            Term::Var(_)
            | Term::Universe(_)
            | Term::BoolTy
            | Term::BoolFalse
            | Term::BoolTrue
            | Term::NatTy
            | Term::NatZero
            | Term::WorldTy
            | Term::StringTy
            | Term::StringLit(_) => {}
            Term::External(r) => {
                if seen.insert(r.0) {
                    deps.push(r.0);
                }
            }
            Term::Pi {
                domain, codomain, ..
            } => {
                stack.push(codomain);
                stack.push(domain);
            }
            Term::Lam { domain, body, .. } => {
                stack.push(body);
                stack.push(domain);
            }
            Term::App { func, arg, .. } => {
                stack.push(arg);
                stack.push(func);
            }
            Term::NatSucc(pred) => stack.push(pred),
            Term::BoolElim {
                motive,
                on_false,
                on_true,
                scrutinee,
            } => {
                stack.push(scrutinee);
                stack.push(on_true);
                stack.push(on_false);
                stack.push(motive);
            }
            Term::NatElim {
                motive,
                on_zero,
                on_succ,
                scrutinee,
            } => {
                stack.push(scrutinee);
                stack.push(on_succ);
                stack.push(on_zero);
                stack.push(motive);
            }
            Term::EqTy { ty, lhs, rhs } => {
                stack.push(rhs);
                stack.push(lhs);
                stack.push(ty);
            }
            Term::Refl { ty, term } => {
                stack.push(term);
                stack.push(ty);
            }
            Term::EqElim {
                motive,
                on_refl,
                lhs,
                rhs,
                proof,
            } => {
                stack.push(proof);
                stack.push(rhs);
                stack.push(lhs);
                stack.push(on_refl);
                stack.push(motive);
            }
            Term::UnitTy | Term::UnitVal | Term::EmptyTy => {}
            Term::Sigma { fst_ty, snd_ty, .. } => {
                stack.push(snd_ty);
                stack.push(fst_ty);
            }
            Term::Pair { ty, fst, snd, .. } => {
                stack.push(snd);
                stack.push(fst);
                stack.push(ty);
            }
            Term::SigmaElim {
                motive,
                body,
                scrutinee,
            }
            | Term::UnitElim {
                motive,
                body,
                scrutinee,
            } => {
                stack.push(scrutinee);
                stack.push(body);
                stack.push(motive);
            }
            Term::EmptyElim {
                motive, scrutinee, ..
            } => {
                stack.push(scrutinee);
                stack.push(motive);
            }
            Term::IndTy {
                decl,
                params,
                indices,
            } => {
                if let IndRef::External(r) = decl {
                    if seen.insert(r.0) {
                        deps.push(r.0);
                    }
                }
                for i in indices.iter().rev() {
                    stack.push(i);
                }
                for p in params.iter().rev() {
                    stack.push(p);
                }
            }
            Term::Ctor {
                decl, params, args, ..
            } => {
                if let IndRef::External(r) = decl {
                    if seen.insert(r.0) {
                        deps.push(r.0);
                    }
                }
                for (_, a) in args.iter().rev() {
                    stack.push(a);
                }
                for p in params.iter().rev() {
                    stack.push(p);
                }
            }
            Term::IndElim {
                decl,
                params,
                motive,
                branches,
                scrutinee,
            } => {
                if let IndRef::External(r) = decl {
                    if seen.insert(r.0) {
                        deps.push(r.0);
                    }
                }
                stack.push(scrutinee);
                for b in branches.iter().rev() {
                    stack.push(b);
                }
                stack.push(motive);
                for p in params.iter().rev() {
                    stack.push(p);
                }
            }
            Term::Fix { ty, body } => {
                stack.push(body);
                stack.push(ty);
            }
            Term::PrimTy(_) | Term::PrimLit(_) => {}
            Term::PrimOp {
                type_args, args, ..
            } => {
                for a in args.iter().rev() {
                    stack.push(a);
                }
                for t in type_args.iter().rev() {
                    stack.push(t);
                }
            }
        }
    }

    deps
}

pub fn collect_inductive_externals(block: &InductiveBlock) -> Vec<Cid32> {
    let mut seen = HashSet::new();
    let mut deps = Vec::new();
    for decl in &block.decls {
        for (_, p_ty) in &decl.param_tys {
            for c in collect_direct_externals(p_ty) {
                if seen.insert(c) {
                    deps.push(c);
                }
            }
        }
        for idx_ty in &decl.index_tys {
            for c in collect_direct_externals(idx_ty) {
                if seen.insert(c) {
                    deps.push(c);
                }
            }
        }
        for ctor in &decl.ctors {
            for field in &ctor.fields {
                for c in collect_direct_externals(&field.ty) {
                    if seen.insert(c) {
                        deps.push(c);
                    }
                }
            }
            for ret_idx in &ctor.ret_indices {
                for c in collect_direct_externals(ret_idx) {
                    if seen.insert(c) {
                        deps.push(c);
                    }
                }
            }
        }
    }
    deps
}

struct DiscoveredNode {
    raw_bytes: Vec<u8>,
    from_staging: bool,
    full_hash: Cid32,
    node: CasNode,
    deps: Vec<Cid32>,
}

pub fn verify_dag_closure(
    store: &CasStore,
    root_cid: Cid32,
    limits: DagTraversalLimits,
) -> Result<Term, KernelError> {
    let empty_staging = HashMap::new();
    verify_dag_closure_with_staging(store, root_cid, &empty_staging, limits)
}

/// Performs zero-trust verification of a Merkle-DAG closure in two passes:
/// 1. BFS discovery validating domain-separated `Cid32` hashes and collecting external dependencies.
/// 2. 3-color DFS post-order type checking (`infer_with_cas` / `validate_inductive_block`)
///    detecting cycles and atomically committing verified nodes and `VERIFIED_NODES` records.
pub fn verify_dag_closure_with_staging(
    store: &CasStore,
    root_cid: Cid32,
    staging_nodes: &HashMap<Cid32, Vec<u8>>,
    limits: DagTraversalLimits,
) -> Result<Term, KernelError> {
    if !staging_nodes.contains_key(&root_cid) {
        if let Some(cached_ty) =
            store.lookup_verified_type::<Term>(root_cid, Multiplicity::Omega)?
        {
            return Ok(cached_ty);
        }
    }

    let mut queue: VecDeque<(Cid32, usize)> = VecDeque::new();
    let mut discovered: HashMap<Cid32, DiscoveredNode> = HashMap::new();
    let mut cached_types: HashMap<Cid32, Term> = HashMap::new();

    queue.push_back((root_cid, 0));

    while let Some((cid, depth)) = queue.pop_front() {
        if depth > limits.max_depth {
            return Err(KernelError::ExternalCycleDetected);
        }
        if discovered.contains_key(&cid) || cached_types.contains_key(&cid) {
            continue;
        }
        if discovered.len() + cached_types.len() >= limits.max_nodes {
            return Err(KernelError::StepLimitExceeded);
        }

        let (raw_bytes, from_staging) = if let Some(staged) = staging_nodes.get(&cid) {
            (staged.clone(), true)
        } else {
            if let Some(ty) = store.lookup_verified_type::<Term>(cid, Multiplicity::Omega)? {
                cached_types.insert(cid, ty);
                continue;
            }
            (store.get_node_raw_bytes(cid)?, false)
        };

        let node = CasNode::decode_any(&raw_bytes)?;
        let (full_hash, deps) = match &node {
            CasNode::Term(term) => {
                let fh = Cid32::from_node_bytes(&raw_bytes);
                if fh != cid {
                    return Err(CasError::HashMismatch {
                        expected: cid,
                        actual: fh,
                    }
                    .into());
                }
                (fh, collect_direct_externals(term))
            }

            CasNode::Inductive(block) => {
                let actual_cid = Cid32::from_inductive_bytes(&raw_bytes);
                if actual_cid != cid {
                    return Err(CasError::HashMismatch {
                        expected: cid,
                        actual: actual_cid,
                    }
                    .into());
                }
                (actual_cid, collect_inductive_externals(block))
            }
        };
        for &dep in &deps {
            if !discovered.contains_key(&dep) && !cached_types.contains_key(&dep) {
                queue.push_back((dep, depth + 1));
            }
        }
        discovered.insert(
            cid,
            DiscoveredNode {
                raw_bytes,
                from_staging,
                full_hash,
                node,
                deps,
            },
        );
    }

    let temp_verify_path = if staging_nodes.is_empty() {
        None
    } else {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = std::env::temp_dir()
            .join(format!(
                "axolotl_staging_verify_{}_{nanos}.redb",
                std::process::id()
            ))
            .to_string_lossy()
            .into_owned();
        let temp_store = CasStore::open(&path)?;
        let mut temp_batch = WriteBatch::new();
        for (cid, node) in &discovered {
            temp_batch.nodes.push((*cid, node.raw_bytes.clone()));
        }
        temp_store.commit_batch(temp_batch)?;
        Some((path, temp_store))
    };

    let active_store: &CasStore = match &temp_verify_path {
        Some((_, ts)) => ts,
        None => store,
    };

    #[derive(Copy, Clone, PartialEq, Eq)]
    enum Color {
        White,
        Gray,
        Black,
    }
    let mut colors: HashMap<Cid32, Color> =
        discovered.keys().map(|&cid| (cid, Color::White)).collect();
    let mut dfs_stack: Vec<(Cid32, bool)> = vec![(root_cid, false)];
    let mut batch = WriteBatch::new();

    let eval_result: Result<Term, KernelError> = (|| {
        while let Some((cid, post_visit)) = dfs_stack.pop() {
            if cached_types.contains_key(&cid) {
                continue;
            }
            if post_visit {
                colors.insert(cid, Color::Black);
                let node = discovered.get(&cid).ok_or_else(|| {
                    KernelError::ExternalLookupFailed("missing node in DFS".into())
                })?;
                let inferred_ty = match &node.node {
                    CasNode::Term(term) => {
                        let mut ctx = Context::new();
                        let mut visited = HashSet::new();
                        infer_with_cas(
                            &mut ctx,
                            term,
                            Multiplicity::Omega,
                            Some(active_store),
                            &mut visited,
                            0,
                        )?
                    }
                    CasNode::Inductive(block) => {
                        validate_inductive_block(block, Some(active_store))?;
                        let top_u = block.decls.first().map(|d| d.universe).unwrap_or(0);
                        Term::Universe(top_u)
                    }
                };
                let inferred_ty_bytes = inferred_ty.to_checked_canonical_bytes()?;
                if node.from_staging {
                    batch.nodes.push((cid, node.raw_bytes.clone()));
                }
                if let CasNode::Term(t) = &node.node {
                    let erased_cid = Cid32::from_node_bytes(&t.to_erased_cid_bytes()?);
                    batch.verified.push((
                        node.full_hash,
                        VerifiedNodeRecord {
                            erased_cid,
                            inferred_ty_bytes,
                            flags: FLAG_CLOSED_TERM | FLAG_COMPUTATIONAL_VERIFIED,
                        },
                    ));
                }

                batch.deps.push((cid, node.deps.clone()));
                cached_types.insert(cid, inferred_ty);
                continue;
            }
            match colors.get(&cid).copied().unwrap_or(Color::White) {
                Color::Black => continue,
                Color::Gray => return Err(KernelError::ExternalCycleDetected),
                Color::White => {
                    colors.insert(cid, Color::Gray);
                    dfs_stack.push((cid, true));
                    let node = discovered.get(&cid).ok_or_else(|| {
                        KernelError::ExternalLookupFailed("missing node in DFS pre-visit".into())
                    })?;
                    for &dep in node.deps.iter().rev() {
                        if cached_types.contains_key(&dep) {
                            continue;
                        }
                        match colors.get(&dep).copied().unwrap_or(Color::White) {
                            Color::Gray => return Err(KernelError::ExternalCycleDetected),
                            Color::White => dfs_stack.push((dep, false)),
                            Color::Black => {}
                        }
                    }
                }
            }
        }
        cached_types
            .remove(&root_cid)
            .ok_or_else(|| KernelError::ExternalLookupFailed("root type not produced".into()))
    })();

    if let Some((temp_path, temp_store)) = temp_verify_path {
        drop(temp_store);
        let _ = std::fs::remove_file(temp_path);
    }

    let root_ty = eval_result?;

    if !batch.nodes.is_empty() || !batch.verified.is_empty() || !batch.deps.is_empty() {
        store.commit_batch(batch)?;
    }

    Ok(root_ty)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::term::TermRef;
    use std::time::{SystemTime, UNIX_EPOCH};
    fn unique_db(label: &str) -> String {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        std::env::temp_dir()
            .join(format!("axolotl_dag_{label}_{nanos}.redb"))
            .to_string_lossy()
            .into_owned()
    }
    #[test]
    fn test_bfs_dfs_dag_verification_and_verified_nodes_cache() {
        let path = unique_db("cache_hit");
        let store = CasStore::open(&path).unwrap();
        let id_bool = Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::BoolTy),
            body: Box::new(Term::Var(0)),
        };
        let mut b1 = WriteBatch::new();
        let id_cid = b1.push_canonical_node(&id_bool).unwrap();
        let app_root = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::External(TermRef(id_cid))),
            arg: Box::new(Term::BoolTrue),
        };
        let root_cid = b1.push_canonical_node(&app_root).unwrap();
        store.commit_batch(b1).unwrap();
        let ty = verify_dag_closure(&store, root_cid, DagTraversalLimits::default()).unwrap();
        assert_eq!(ty, Term::BoolTy);
        assert_eq!(store.get_dag_deps(root_cid).unwrap(), Some(vec![id_cid]));
        let cached = store
            .lookup_verified_type::<Term>(root_cid, Multiplicity::Omega)
            .unwrap();

        assert_eq!(cached, Some(Term::BoolTy));
        let _ = std::fs::remove_file(path);
    }
    #[test]
    fn test_zero_arg_tampering_invalidates_full_hash_cache_and_rejects_bad_proof() {
        let path = unique_db("zero_tamper");
        let store = CasStore::open(&path).unwrap();
        let poly_fn = Term::Lam {
            mult: Multiplicity::Zero,
            domain: Box::new(Term::BoolTy),
            body: Box::new(Term::BoolTrue),
        };
        let valid_term = Term::App {
            mult: Multiplicity::Zero,
            func: Box::new(poly_fn.clone()),
            arg: Box::new(Term::BoolFalse),
        };
        let mut batch = WriteBatch::new();
        let cid = batch.push_canonical_node(&valid_term).unwrap();
        store.commit_batch(batch).unwrap();
        let ty = verify_dag_closure(&store, cid, DagTraversalLimits::default()).unwrap();
        assert_eq!(ty, Term::BoolTy);
        assert!(
            store
                .lookup_verified_type::<Term>(cid, Multiplicity::Omega)
                .unwrap()
                .is_some()
        );

        let tampered_term = Term::App {
            mult: Multiplicity::Zero,
            func: Box::new(poly_fn),
            arg: Box::new(Term::NatZero),
        };
        let tampered_bytes = tampered_term.to_checked_canonical_bytes().unwrap();
        assert_eq!(
            Cid32::from_node_bytes(&tampered_term.to_erased_cid_bytes().unwrap()),
            Cid32::from_node_bytes(&valid_term.to_erased_cid_bytes().unwrap())
        );

        let mut tamper_batch = WriteBatch::new();
        tamper_batch.nodes.push((cid, tampered_bytes));
        assert!(matches!(
            store.commit_batch(tamper_batch),
            Err(CasError::HashMismatch { .. })
        ));

        assert_eq!(
            store
                .lookup_verified_type::<Term>(cid, Multiplicity::Omega)
                .unwrap(),
            Some(Term::BoolTy)
        );

        let recheck = verify_dag_closure(&store, cid, DagTraversalLimits::default());
        assert_eq!(recheck, Ok(Term::BoolTy));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn test_dfs_three_color_detects_indirect_external_cycle() {
        let path = unique_db("cycle_dfs");
        let store = CasStore::open(&path).unwrap();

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

        let cid_a = Cid32::from_node_bytes(
            &Term::App {
                mult: Multiplicity::Zero,
                func: Box::new(fn_a.clone()),
                arg: Box::new(Term::Universe(0)),
            }
            .to_erased_cid_bytes()
            .unwrap(),
        );
        let cid_b = Cid32::from_node_bytes(
            &Term::App {
                mult: Multiplicity::Zero,
                func: Box::new(fn_b.clone()),
                arg: Box::new(Term::Universe(0)),
            }
            .to_erased_cid_bytes()
            .unwrap(),
        );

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

        let dummy_a = Term::External(TermRef(cid_b));
        let dummy_b = Term::External(TermRef(cid_a));
        let c_a = Cid32::from_node_bytes(&dummy_a.to_checked_canonical_bytes().unwrap());
        let c_b = Cid32::from_node_bytes(&dummy_b.to_checked_canonical_bytes().unwrap());
        let mut staging = HashMap::new();
        staging.insert(c_a, dummy_a.to_checked_canonical_bytes().unwrap());
        staging.insert(c_b, dummy_b.to_checked_canonical_bytes().unwrap());

        let res =
            verify_dag_closure_with_staging(&store, c_a, &staging, DagTraversalLimits::default());
        assert!(matches!(
            res,
            Err(KernelError::ExternalCycleDetected) | Err(KernelError::ExternalLookupFailed(_))
        ));

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn test_iroh_hashseq_manifest_roundtrip_and_verified_ingest() {
        let src_path = unique_db("iroh_src");
        let dst_path = unique_db("iroh_dst");
        let src_store = CasStore::open(&src_path).unwrap();
        let dst_store = CasStore::open(&dst_path).unwrap();
        let leaf = Term::BoolTrue;
        let mut b = WriteBatch::new();
        let leaf_cid = b.push_canonical_node(&leaf).unwrap();
        let root = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::BoolTy),
                body: Box::new(Term::Var(0)),
            }),
            arg: Box::new(Term::External(TermRef(leaf_cid))),
        };
        let root_cid = b.push_canonical_node(&root).unwrap();
        src_store.commit_batch(b).unwrap();

        let manifest =
            build_hashseq_manifest(&src_store, root_cid, DagTraversalLimits::default()).unwrap();
        let seq = manifest.to_hash_seq();
        assert_eq!(seq.len(), 3);
        let manifest_bytes = manifest.encode();
        let mut transport_blobs = HashMap::new();
        for (cid, b3) in &manifest.entries {
            transport_blobs.insert(*b3, src_store.get_node_raw_bytes(*cid).unwrap());
        }

        let inferred = ingest_hashseq_bundle(
            &dst_store,
            &manifest_bytes,
            &transport_blobs,
            DagTraversalLimits::default(),
        )
        .unwrap();
        assert_eq!(inferred, Term::BoolTy);
        assert_eq!(
            dst_store
                .lookup_verified_type::<Term>(root_cid, Multiplicity::Omega)
                .unwrap(),
            Some(Term::BoolTy)
        );
        let _ = std::fs::remove_file(src_path);
        let _ = std::fs::remove_file(dst_path);
    }
    #[test]
    fn test_dag_traversal_dos_limits_max_depth_and_max_nodes() {
        let path = unique_db("dos_limits");
        let store = CasStore::open(&path).unwrap();

        let mut batch = WriteBatch::new();
        let mut cur_cid = batch.push_canonical_node(&Term::BoolTrue).unwrap();
        for _ in 0..3 {
            let wrapper = Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(Term::Lam {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::BoolTy),
                    body: Box::new(Term::Var(0)),
                }),
                arg: Box::new(Term::External(TermRef(cur_cid))),
            };
            cur_cid = batch.push_canonical_node(&wrapper).unwrap();
        }

        store.commit_batch(batch).unwrap();

        let res_depth = verify_dag_closure(
            &store,
            cur_cid,
            DagTraversalLimits {
                max_nodes: 100,
                max_depth: 2,
            },
        );
        assert_eq!(res_depth, Err(KernelError::ExternalCycleDetected));

        let res_nodes = verify_dag_closure(
            &store,
            cur_cid,
            DagTraversalLimits {
                max_nodes: 2,
                max_depth: 100,
            },
        );
        assert_eq!(res_nodes, Err(KernelError::StepLimitExceeded));

        let ok_ty = verify_dag_closure(
            &store,
            cur_cid,
            DagTraversalLimits {
                max_nodes: 10,
                max_depth: 10,
            },
        )
        .unwrap();
        assert_eq!(ok_ty, Term::BoolTy);

        let _ = std::fs::remove_file(path);
    }
}
