use std::collections::HashMap;

use iroh::{Endpoint, EndpointAddr, protocol::Router};
use iroh_blobs::{
    ALPN as BLOBS_ALPN, BlobFormat, BlobsProtocol, Hash, HashAndFormat, api::Store as BlobStore,
    hashseq::HashSeq, store::mem::MemStore,
};

use crate::cas::{CasStore, Cid32};
use crate::dag_sync::{DagTraversalLimits, build_hashseq_manifest, ingest_hashseq_bundle};

use crate::kernel::KernelError;
use crate::term::Term;

/// Publishes the transitive Merkle-DAG closure rooted at `root_cid` into `blob_store`
/// as a `BlobFormat::HashSeq` bundle (index `0` = encoded `HashSeqManifest`, indices `1..N` = nodes).
pub async fn publish_dag_to_iroh(
    cas_store: &CasStore,
    blob_store: &BlobStore,
    root_cid: Cid32,
    limits: DagTraversalLimits,
) -> Result<HashAndFormat, KernelError> {
    let manifest = build_hashseq_manifest(cas_store, root_cid, limits)?;
    let manifest_bytes = manifest.encode();

    let manifest_tag = blob_store
        .blobs()
        .add_bytes(manifest_bytes)
        .await
        .map_err(|e| KernelError::ExternalLookupFailed(format!("iroh add manifest: {e}")))?;

    let mut hashes = Vec::with_capacity(1 + manifest.entries.len());
    hashes.push(manifest_tag.hash);

    for (cid, expected_b3) in &manifest.entries {
        let raw_bytes = cas_store.get_node_raw_bytes(*cid)?;
        let node_tag = blob_store
            .blobs()
            .add_bytes(raw_bytes)
            .await
            .map_err(|e| KernelError::ExternalLookupFailed(format!("iroh add node: {e}")))?;

        if *node_tag.hash.as_bytes() != *expected_b3 {
            return Err(KernelError::ExternalLookupFailed(
                "BLAKE3 hash mismatch when publishing node to iroh-blobs".into(),
            ));
        }

        hashes.push(node_tag.hash);
    }

    let hash_seq: HashSeq = hashes.into_iter().collect();
    let seq_bytes = hash_seq.into_inner();
    let seq_tag = blob_store
        .blobs()
        .add_bytes_with_opts((seq_bytes, BlobFormat::HashSeq))
        .await
        .map_err(|e| KernelError::ExternalLookupFailed(format!("iroh add HashSeq: {e}")))?;

    Ok(seq_tag.hash_and_format())
}

/// Fetches a `HashSeq` DAG bundle from `provider_addr` over QUIC (`iroh-blobs`) and runs
/// zero-trust transport + TCB type verification (`ingest_hashseq_bundle`) before persisting to `cas_store`.
pub async fn fetch_and_verify_dag_from_peer(
    cas_store: &CasStore,
    blob_store: &BlobStore,
    endpoint: &Endpoint,
    provider_addr: EndpointAddr,
    seq_hash: Hash,
    limits: DagTraversalLimits,
) -> Result<Term, KernelError> {
    let conn = endpoint
        .connect(provider_addr, BLOBS_ALPN)
        .await
        .map_err(|e| KernelError::ExternalLookupFailed(format!("iroh connect peer: {e}")))?;

    blob_store
        .remote()
        .fetch(conn, HashAndFormat::hash_seq(seq_hash))
        .await
        .map_err(|e| KernelError::ExternalLookupFailed(format!("iroh fetch HashSeq: {e}")))?;

    let seq_raw = blob_store
        .blobs()
        .get_bytes(seq_hash)
        .await
        .map_err(|e| KernelError::ExternalLookupFailed(format!("iroh read HashSeq: {e}")))?;
    let hash_seq = HashSeq::try_from(seq_raw)
        .map_err(|e| KernelError::ExternalLookupFailed(format!("invalid HashSeq: {e}")))?;

    let mut iter = hash_seq.iter();
    let manifest_hash = iter.next().ok_or_else(|| {
        KernelError::ExternalLookupFailed("empty HashSeq: missing manifest at index 0".into())
    })?;

    let manifest_bytes = blob_store
        .blobs()
        .get_bytes(manifest_hash)
        .await
        .map_err(|e| KernelError::ExternalLookupFailed(format!("iroh read manifest: {e}")))?;

    let mut blobs_by_blake3: HashMap<[u8; 32], Vec<u8>> = HashMap::new();
    for node_hash in iter {
        let bytes = blob_store
            .blobs()
            .get_bytes(node_hash)
            .await
            .map_err(|e| KernelError::ExternalLookupFailed(format!("iroh read node: {e}")))?;
        blobs_by_blake3.insert(*node_hash.as_bytes(), bytes.to_vec());
    }

    ingest_hashseq_bundle(cas_store, &manifest_bytes, &blobs_by_blake3, limits)
}

/// Spawns an `iroh` protocol router serving `BLOBS_ALPN` requests from `mem_store`.
pub fn spawn_blobs_provider(endpoint: Endpoint, mem_store: &MemStore) -> Router {
    let blobs_proto = BlobsProtocol::new(mem_store, None);
    Router::builder(endpoint)
        .accept(BLOBS_ALPN, blobs_proto)
        .spawn()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cas::{CanonicalEncode, WriteBatch};
    use crate::dag_sync::HashSeqManifest;
    use crate::term::{Multiplicity, TermRef};

    use crate::wasm_backend::compile_and_run_term_with_fuel;
    use iroh::endpoint::presets;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_db(label: &str) -> String {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        std::env::temp_dir()
            .join(format!("axolotl_p2p_{label}_{nanos}.redb"))
            .to_string_lossy()
            .into_owned()
    }

    #[tokio::test]
    async fn test_end_to_end_iroh_blobs_p2p_sync_verify_and_wasm_exec() {
        let src_db = unique_db("provider");
        let dst_db = unique_db("consumer");
        let src_cas = CasStore::open(&src_db).unwrap();
        let dst_cas = CasStore::open(&dst_db).unwrap();

        let forty_two = Term::NatSucc(Box::new(Term::NatSucc(Box::new(Term::NatZero))));
        let mut batch = WriteBatch::new();
        let leaf_cid = batch.push_canonical_node(&forty_two).unwrap();
        let root_term = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::Var(0)),
            }),
            arg: Box::new(Term::External(TermRef(leaf_cid))),
        };
        let root_cid = batch.push_canonical_node(&root_term).unwrap();
        src_cas.commit_batch(batch).unwrap();

        let provider_ep = Endpoint::builder(presets::Minimal)
            .clear_ip_transports()
            .bind_addr("127.0.0.1:0")
            .unwrap()
            .bind()
            .await
            .unwrap();
        let provider_store = MemStore::new();
        let provider_router = spawn_blobs_provider(provider_ep.clone(), &provider_store);

        let published = publish_dag_to_iroh(
            &src_cas,
            &provider_store,
            root_cid,
            DagTraversalLimits::default(),
        )
        .await
        .unwrap();
        assert_eq!(published.format, BlobFormat::HashSeq);

        let consumer_ep = Endpoint::builder(presets::Minimal)
            .clear_ip_transports()
            .bind_addr("127.0.0.1:0")
            .unwrap()
            .bind()
            .await
            .unwrap();
        let consumer_store = MemStore::new();

        let provider_addr = provider_ep.addr();
        let inferred_ty = fetch_and_verify_dag_from_peer(
            &dst_cas,
            &consumer_store,
            &consumer_ep,
            provider_addr,
            published.hash,
            DagTraversalLimits::default(),
        )
        .await
        .unwrap();

        assert_eq!(inferred_ty, Term::NatTy);
        assert_eq!(
            dst_cas
                .lookup_verified_type::<Term>(root_cid, Multiplicity::Omega)
                .unwrap(),
            Some(Term::NatTy)
        );

        let resolved_root = dst_cas.get_node::<Term>(root_cid).unwrap();
        let resolved_leaf = dst_cas.get_node::<Term>(leaf_cid).unwrap();
        let inlined = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::NatTy),
                body: Box::new(Term::Var(0)),
            }),
            arg: Box::new(resolved_leaf),
        };
        assert_eq!(
            resolved_root,
            Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(Term::Lam {
                    mult: Multiplicity::Omega,
                    domain: Box::new(Term::NatTy),
                    body: Box::new(Term::Var(0)),
                }),
                arg: Box::new(Term::External(TermRef(leaf_cid))),
            }
        );
        assert_eq!(compile_and_run_term_with_fuel(&inlined, 10_000).unwrap(), 2);

        provider_router.shutdown().await.unwrap();
        consumer_ep.close().await;
        let _ = std::fs::remove_file(src_db);
        let _ = std::fs::remove_file(dst_db);
    }
    #[tokio::test]
    async fn test_p2p_malicious_peer_ill_typed_term_and_corrupt_manifest_rejected() {
        let dst_db = unique_db("victim");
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

        let ill_typed = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::BoolTy),
                body: Box::new(Term::Var(0)),
            }),
            arg: Box::new(Term::NatZero),
        };
        let raw_bad = ill_typed.to_checked_canonical_bytes().unwrap();
        let bad_cid = Cid32::from_node_bytes(&ill_typed.to_erased_cid_bytes().unwrap());
        let bad_b3 = *blake3::hash(&raw_bad).as_bytes();

        let manifest_a = HashSeqManifest {
            root_cid: bad_cid,
            entries: vec![(bad_cid, bad_b3)],
        };
        let m_tag_a = evil_store
            .blobs()
            .add_bytes(manifest_a.encode())
            .await
            .unwrap();
        let n_tag_a = evil_store.blobs().add_bytes(raw_bad).await.unwrap();
        let seq_a: HashSeq = [m_tag_a.hash, n_tag_a.hash].into_iter().collect();
        let seq_tag_a = evil_store
            .blobs()
            .add_bytes_with_opts((seq_a.into_inner(), BlobFormat::HashSeq))
            .await
            .unwrap();

        let m_tag_b = evil_store
            .blobs()
            .add_bytes(vec![0xDE, 0xAD, 0xBE, 0xEF])
            .await
            .unwrap();
        let seq_b: HashSeq = [m_tag_b.hash].into_iter().collect();
        let seq_tag_b = evil_store
            .blobs()
            .add_bytes_with_opts((seq_b.into_inner(), BlobFormat::HashSeq))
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

        let res_a = fetch_and_verify_dag_from_peer(
            &dst_cas,
            &victim_store,
            &victim_ep,
            evil_addr.clone(),
            seq_tag_a.hash,
            DagTraversalLimits::default(),
        )
        .await;
        assert_eq!(res_a, Err(KernelError::TypeMismatch));
        assert!(matches!(
            dst_cas.lookup_verified_type::<Term>(bad_cid, Multiplicity::Omega),
            Err(crate::cas::CasError::MissingCid(c)) if c == bad_cid
        ));

        let res_b = fetch_and_verify_dag_from_peer(
            &dst_cas,
            &victim_store,
            &victim_ep,
            evil_addr,
            seq_tag_b.hash,
            DagTraversalLimits::default(),
        )
        .await;
        assert!(matches!(res_b, Err(KernelError::ExternalLookupFailed(_))));

        evil_router.shutdown().await.unwrap();
        victim_ep.close().await;
        let _ = std::fs::remove_file(dst_db);
    }
    #[tokio::test]
    async fn test_p2p_diamond_dag_deduplication_and_cache_reuse() {
        let src_db = unique_db("diamond_src");
        let dst_db = unique_db("diamond_dst");
        let src_cas = CasStore::open(&src_db).unwrap();
        let dst_cas = CasStore::open(&dst_db).unwrap();

        let shared_leaf = Term::NatSucc(Box::new(Term::NatZero));
        let mut batch = WriteBatch::new();
        let leaf_cid = batch.push_canonical_node(&shared_leaf).unwrap();

        let mk_branch = |extra_succ: bool| Term::Lam {
            mult: Multiplicity::Omega,
            domain: Box::new(Term::NatTy),
            body: Box::new(if extra_succ {
                Term::NatSucc(Box::new(Term::External(TermRef(leaf_cid))))
            } else {
                Term::External(TermRef(leaf_cid))
            }),
        };
        let left_cid = batch.push_canonical_node(&mk_branch(false)).unwrap();
        let right_cid = batch.push_canonical_node(&mk_branch(true)).unwrap();

        let root = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::External(TermRef(right_cid))),
            arg: Box::new(Term::App {
                mult: Multiplicity::Omega,
                func: Box::new(Term::External(TermRef(left_cid))),
                arg: Box::new(Term::NatZero),
            }),
        };
        let root_cid = batch.push_canonical_node(&root).unwrap();
        src_cas.commit_batch(batch).unwrap();

        let provider_ep = Endpoint::builder(presets::Minimal)
            .clear_ip_transports()
            .bind_addr("127.0.0.1:0")
            .unwrap()
            .bind()
            .await
            .unwrap();
        let provider_store = MemStore::new();
        let provider_router = spawn_blobs_provider(provider_ep.clone(), &provider_store);

        let published = publish_dag_to_iroh(
            &src_cas,
            &provider_store,
            root_cid,
            DagTraversalLimits::default(),
        )
        .await
        .unwrap();

        let seq_bytes = provider_store
            .blobs()
            .get_bytes(published.hash)
            .await
            .unwrap();
        let seq = HashSeq::try_from(seq_bytes).unwrap();
        assert_eq!(seq.len(), 5);

        let consumer_ep = Endpoint::builder(presets::Minimal)
            .clear_ip_transports()
            .bind_addr("127.0.0.1:0")
            .unwrap()
            .bind()
            .await
            .unwrap();
        let consumer_store = MemStore::new();

        let ty1 = fetch_and_verify_dag_from_peer(
            &dst_cas,
            &consumer_store,
            &consumer_ep,
            provider_ep.addr(),
            published.hash,
            DagTraversalLimits::default(),
        )
        .await
        .unwrap();
        assert_eq!(ty1, Term::NatTy);
        assert_eq!(
            dst_cas
                .lookup_verified_type::<Term>(leaf_cid, Multiplicity::Omega)
                .unwrap(),
            Some(Term::NatTy)
        );

        let ty2 = fetch_and_verify_dag_from_peer(
            &dst_cas,
            &consumer_store,
            &consumer_ep,
            provider_ep.addr(),
            published.hash,
            DagTraversalLimits::default(),
        )
        .await
        .unwrap();
        assert_eq!(ty2, Term::NatTy);

        provider_router.shutdown().await.unwrap();
        consumer_ep.close().await;
        let _ = std::fs::remove_file(src_db);
        let _ = std::fs::remove_file(dst_db);
    }

    #[tokio::test]
    async fn test_p2p_dos_limits_and_missing_remote_blob_failures() {
        let src_db = unique_db("dos_src");
        let dst_db = unique_db("dos_dst");
        let src_cas = CasStore::open(&src_db).unwrap();
        let dst_cas = CasStore::open(&dst_db).unwrap();

        let leaf = Term::BoolTrue;
        let mut batch = WriteBatch::new();
        let leaf_cid = batch.push_canonical_node(&leaf).unwrap();
        let root = Term::App {
            mult: Multiplicity::Omega,
            func: Box::new(Term::Lam {
                mult: Multiplicity::Omega,
                domain: Box::new(Term::BoolTy),
                body: Box::new(Term::Var(0)),
            }),
            arg: Box::new(Term::External(TermRef(leaf_cid))),
        };
        let root_cid = batch.push_canonical_node(&root).unwrap();
        src_cas.commit_batch(batch).unwrap();

        let provider_ep = Endpoint::builder(presets::Minimal)
            .clear_ip_transports()
            .bind_addr("127.0.0.1:0")
            .unwrap()
            .bind()
            .await
            .unwrap();
        let provider_store = MemStore::new();
        let provider_router = spawn_blobs_provider(provider_ep.clone(), &provider_store);

        let pub_err = publish_dag_to_iroh(
            &src_cas,
            &provider_store,
            root_cid,
            DagTraversalLimits {
                max_nodes: 1,
                max_depth: 10,
            },
        )
        .await;
        assert_eq!(pub_err, Err(KernelError::StepLimitExceeded));

        let published = publish_dag_to_iroh(
            &src_cas,
            &provider_store,
            root_cid,
            DagTraversalLimits::default(),
        )
        .await
        .unwrap();

        let consumer_ep = Endpoint::builder(presets::Minimal)
            .clear_ip_transports()
            .bind_addr("127.0.0.1:0")
            .unwrap()
            .bind()
            .await
            .unwrap();
        let consumer_store = MemStore::new();

        let depth_err = fetch_and_verify_dag_from_peer(
            &dst_cas,
            &consumer_store,
            &consumer_ep,
            provider_ep.addr(),
            published.hash,
            DagTraversalLimits {
                max_nodes: 10,
                max_depth: 0,
            },
        )
        .await;
        assert_eq!(depth_err, Err(KernelError::ExternalCycleDetected));

        let nonexistent_seq = Hash::from_bytes([0xEE; 32]);
        let missing_err = fetch_and_verify_dag_from_peer(
            &dst_cas,
            &consumer_store,
            &consumer_ep,
            provider_ep.addr(),
            nonexistent_seq,
            DagTraversalLimits::default(),
        )
        .await;
        assert!(matches!(
            missing_err,
            Err(KernelError::ExternalLookupFailed(_))
        ));

        provider_router.shutdown().await.unwrap();
        consumer_ep.close().await;
        let _ = std::fs::remove_file(src_db);
        let _ = std::fs::remove_file(dst_db);
    }
    #[tokio::test]
    async fn test_p2p_adversarial_hashseq_reordering_poisoning_and_partial_graph() {
        let dst_db = unique_db("adv_heavy");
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

        let leaf = Term::NatZero;
        let leaf_bytes = leaf.to_checked_canonical_bytes().unwrap();
        let leaf_cid = Cid32::from_node_bytes(&leaf.to_erased_cid_bytes().unwrap());
        let leaf_b3 = *blake3::hash(&leaf_bytes).as_bytes();

        let root = Term::NatSucc(Box::new(Term::External(TermRef(leaf_cid))));
        let root_bytes = root.to_checked_canonical_bytes().unwrap();
        let root_cid = Cid32::from_node_bytes(&root.to_erased_cid_bytes().unwrap());
        let root_b3 = *blake3::hash(&root_bytes).as_bytes();

        let partial_manifest = HashSeqManifest {
            root_cid,
            entries: vec![(root_cid, root_b3), (leaf_cid, leaf_b3)],
        };
        let pm_tag = evil_store
            .blobs()
            .add_bytes(partial_manifest.encode())
            .await
            .unwrap();
        let r_tag = evil_store
            .blobs()
            .add_bytes(root_bytes.clone())
            .await
            .unwrap();
        let partial_seq: HashSeq = [pm_tag.hash, r_tag.hash].into_iter().collect();
        let partial_seq_tag = evil_store
            .blobs()
            .add_bytes_with_opts((partial_seq.into_inner(), BlobFormat::HashSeq))
            .await
            .unwrap();

        let bad_bytes = Term::BoolTrue.to_checked_canonical_bytes().unwrap();
        let bad_b3 = *blake3::hash(&bad_bytes).as_bytes();
        let poison_manifest = HashSeqManifest {
            root_cid: leaf_cid,
            entries: vec![(leaf_cid, leaf_b3), (leaf_cid, bad_b3)],
        };
        let pom_tag = evil_store
            .blobs()
            .add_bytes(poison_manifest.encode())
            .await
            .unwrap();
        let l_tag = evil_store
            .blobs()
            .add_bytes(leaf_bytes.clone())
            .await
            .unwrap();
        let bad_tag = evil_store.blobs().add_bytes(bad_bytes).await.unwrap();
        let poison_seq: HashSeq = [pom_tag.hash, l_tag.hash, bad_tag.hash]
            .into_iter()
            .collect();
        let poison_seq_tag = evil_store
            .blobs()
            .add_bytes_with_opts((poison_seq.into_inner(), BlobFormat::HashSeq))
            .await
            .unwrap();

        let valid_manifest = HashSeqManifest {
            root_cid,
            entries: vec![(root_cid, root_b3), (leaf_cid, leaf_b3)],
        };
        let vm_tag = evil_store
            .blobs()
            .add_bytes(valid_manifest.encode())
            .await
            .unwrap();
        let junk_tag = evil_store
            .blobs()
            .add_bytes(b"lixo_ignorado_pelo_manifesto".to_vec())
            .await
            .unwrap();

        let reordered_seq: HashSeq = [vm_tag.hash, l_tag.hash, r_tag.hash, junk_tag.hash]
            .into_iter()
            .collect();
        let reordered_seq_tag = evil_store
            .blobs()
            .add_bytes_with_opts((reordered_seq.into_inner(), BlobFormat::HashSeq))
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

        let res_partial = fetch_and_verify_dag_from_peer(
            &dst_cas,
            &victim_store,
            &victim_ep,
            evil_addr.clone(),
            partial_seq_tag.hash,
            DagTraversalLimits::default(),
        )
        .await;
        assert!(matches!(
            res_partial,
            Err(KernelError::ExternalLookupFailed(_))
        ));

        let res_poison = fetch_and_verify_dag_from_peer(
            &dst_cas,
            &victim_store,
            &victim_ep,
            evil_addr.clone(),
            poison_seq_tag.hash,
            DagTraversalLimits::default(),
        )
        .await;
        assert!(matches!(
            res_poison,
            Err(KernelError::ExternalLookupFailed(_))
        ));

        let res_reordered = fetch_and_verify_dag_from_peer(
            &dst_cas,
            &victim_store,
            &victim_ep,
            evil_addr,
            reordered_seq_tag.hash,
            DagTraversalLimits::default(),
        )
        .await
        .unwrap();
        assert_eq!(res_reordered, Term::NatTy);

        evil_router.shutdown().await.unwrap();
        victim_ep.close().await;
        let _ = std::fs::remove_file(dst_db);
    }

    #[tokio::test]
    async fn test_p2p_concurrent_multi_consumer_swarm_sync() {
        use std::sync::Arc;

        let src_db = unique_db("swarm_src");
        let src_cas = CasStore::open(&src_db).unwrap();

        let term = Term::NatSucc(Box::new(Term::NatSucc(Box::new(Term::NatZero))));
        let mut batch = WriteBatch::new();
        let root_cid = batch.push_canonical_node(&term).unwrap();
        src_cas.commit_batch(batch).unwrap();

        let provider_ep = Endpoint::builder(presets::Minimal)
            .clear_ip_transports()
            .bind_addr("127.0.0.1:0")
            .unwrap()
            .bind()
            .await
            .unwrap();
        let provider_store = MemStore::new();
        let provider_router = spawn_blobs_provider(provider_ep.clone(), &provider_store);

        let published = publish_dag_to_iroh(
            &src_cas,
            &provider_store,
            root_cid,
            DagTraversalLimits::default(),
        )
        .await
        .unwrap();

        let shared_dst_db = unique_db("swarm_shared_dst");
        let shared_cas = Arc::new(CasStore::open(&shared_dst_db).unwrap());
        let provider_addr = provider_ep.addr();

        let mut tasks = Vec::new();
        for _ in 0..6 {
            let cas = Arc::clone(&shared_cas);
            let addr = provider_addr.clone();
            let seq_hash = published.hash;
            tasks.push(tokio::spawn(async move {
                let ep = Endpoint::builder(presets::Minimal)
                    .clear_ip_transports()
                    .bind_addr("127.0.0.1:0")
                    .unwrap()
                    .bind()
                    .await
                    .unwrap();
                let mem = MemStore::new();
                let ty = fetch_and_verify_dag_from_peer(
                    &cas,
                    &mem,
                    &ep,
                    addr,
                    seq_hash,
                    DagTraversalLimits::default(),
                )
                .await
                .unwrap();
                ep.close().await;
                ty
            }));
        }

        for t in tasks {
            assert_eq!(t.await.unwrap(), Term::NatTy);
        }
        assert_eq!(
            shared_cas
                .lookup_verified_type::<Term>(root_cid, Multiplicity::Omega)
                .unwrap(),
            Some(Term::NatTy)
        );

        provider_router.shutdown().await.unwrap();
        let _ = std::fs::remove_file(src_db);
        let _ = std::fs::remove_file(shared_dst_db);
    }
}
