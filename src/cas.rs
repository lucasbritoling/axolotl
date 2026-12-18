use crate::term::{MAX_CTOR_ARGS, MAX_IND_ARITY, Multiplicity, Term};
use redb::{Database, ReadableDatabase, ReadableTable, TableDefinition};
use std::collections::HashMap;
use std::io;

/// BLAKE3 derive-key domain separation contexts to prevent cross-table hash collisions.
pub const NODE_DOMAIN: &str = "axolotl.cas.node.v1";
pub const BLOB_DOMAIN: &str = "axolotl.cas.blob.v1";
pub const INDUCTIVE_DOMAIN: &str = "axolotl.cas.inductive.v1";

pub const CAS_NODES: TableDefinition<[u8; 32], &[u8]> = TableDefinition::new("axolotl_cas_nodes");
pub const CAS_BLOBS: TableDefinition<[u8; 32], &[u8]> = TableDefinition::new("axolotl_cas_blobs");
pub const SYMBOLS: TableDefinition<&str, [u8; 32]> = TableDefinition::new("axolotl_symbols");
pub const VERIFIED_NODES: TableDefinition<[u8; 32], &[u8]> =
    TableDefinition::new("axolotl_verified_nodes");
pub const DAG_DEPS: TableDefinition<[u8; 32], &[u8]> = TableDefinition::new("axolotl_dag_deps");

/// Indicates the term has no free De Bruijn variables and passed TCB verification.
pub const FLAG_CLOSED_TERM: u8 = 0x01;

/// Indicates the term was verified under non-zero multiplicity (including full QTT linearity checks).
/// Records lacking this flag are only valid for erased (`Zero`) lookups.
pub const FLAG_COMPUTATIONAL_VERIFIED: u8 = 0x02;

/// Cached verification metadata stored in `VERIFIED_NODES`, keyed by the full (non-erased) canonical hash.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedNodeRecord {
    pub erased_cid: Cid32,
    pub inferred_ty_bytes: Vec<u8>,
    pub flags: u8,
}

impl VerifiedNodeRecord {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(32 + 1 + 4 + self.inferred_ty_bytes.len());
        out.extend_from_slice(&self.erased_cid.0);
        out.push(self.flags);
        out.extend_from_slice(&(self.inferred_ty_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.inferred_ty_bytes);
        out
    }

    pub fn from_bytes(input: &[u8]) -> Result<Self, CasError> {
        if input.len() < 37 {
            return Err(CasError::InvalidEncoding);
        }
        let mut cid = [0u8; 32];
        cid.copy_from_slice(&input[0..32]);
        let flags = input[32];
        let mut len_buf = [0u8; 4];
        len_buf.copy_from_slice(&input[33..37]);
        let ty_len = u32::from_le_bytes(len_buf) as usize;
        let expected_len = 37usize
            .checked_add(ty_len)
            .ok_or(CasError::InvalidEncoding)?;
        if input.len() != expected_len {
            return Err(CasError::InvalidEncoding);
        }
        Ok(Self {
            erased_cid: Cid32(cid),
            inferred_ty_bytes: input[37..].to_vec(),
            flags,
        })
    }
}

/// 32-byte domain-separated BLAKE3 Content Identifier.
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Cid32(pub [u8; 32]);

impl Cid32 {
    pub fn from_canonical_bytes(domain_ctx: &str, canonical: &[u8]) -> Self {
        let mut hasher = blake3::Hasher::new_derive_key(domain_ctx);
        hasher.update(canonical);
        Self(*hasher.finalize().as_bytes())
    }

    pub fn from_node_bytes(canonical: &[u8]) -> Self {
        Self::from_canonical_bytes(NODE_DOMAIN, canonical)
    }

    pub fn from_blob_bytes(canonical: &[u8]) -> Self {
        Self::from_canonical_bytes(BLOB_DOMAIN, canonical)
    }

    pub fn from_inductive_bytes(canonical: &[u8]) -> Self {
        Self::from_canonical_bytes(INDUCTIVE_DOMAIN, canonical)
    }
}

/// Deterministic binary serialization for content-addressed AST nodes and inductive definitions.
pub trait CanonicalEncode {
    fn try_encode_canonical(&self, out: &mut Vec<u8>) -> Result<(), CasError>;

    fn encode_canonical(&self, out: &mut Vec<u8>) {
        if self.try_encode_canonical(out).is_err() {
            out.clear();
        }
    }

    fn decode_canonical(input: &[u8]) -> Result<Self, CasError>
    where
        Self: Sized;

    fn to_canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.encode_canonical(&mut out);
        out
    }

    fn to_checked_canonical_bytes(&self) -> Result<Vec<u8>, CasError> {
        let mut out = Vec::new();
        self.try_encode_canonical(&mut out)?;
        Ok(out)
    }

    /// Serializes the node with `Multiplicity::Zero` subterms erased to `Universe(0)` for
    /// secondary code-deduplication indexing (`VerifiedNodeRecord::erased_cid`).
    fn to_erased_cid_bytes(&self) -> Result<Vec<u8>, CasError> {
        self.to_checked_canonical_bytes()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CtorField {
    pub mult: Multiplicity,
    pub ty: Term,
    pub is_recursive: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CtorDecl {
    pub fields: Vec<CtorField>,
    pub ret_indices: Vec<Term>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InductiveDecl {
    pub num_params: u32,
    pub param_tys: Vec<(Multiplicity, Term)>,
    pub index_tys: Vec<Term>,
    pub universe: u32,
    pub ctors: Vec<CtorDecl>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InductiveBlock {
    pub decls: Vec<InductiveDecl>,
}

pub const INDUCTIVE_MAGIC: &[u8; 4] = b"AXIB";

impl CanonicalEncode for InductiveBlock {
    fn try_encode_canonical(&self, out: &mut Vec<u8>) -> Result<(), CasError> {
        if self.decls.is_empty() || self.decls.len() > MAX_IND_ARITY as usize {
            return Err(CasError::InvalidEncoding);
        }
        out.extend_from_slice(INDUCTIVE_MAGIC);
        out.extend_from_slice(&(self.decls.len() as u32).to_le_bytes());

        for decl in &self.decls {
            if decl.num_params > MAX_IND_ARITY
                || decl.param_tys.len() != decl.num_params as usize
                || decl.index_tys.len() > MAX_IND_ARITY as usize
                || decl.ctors.len() > MAX_IND_ARITY as usize
            {
                return Err(CasError::InvalidEncoding);
            }
            out.extend_from_slice(&decl.num_params.to_le_bytes());
            out.extend_from_slice(&(decl.index_tys.len() as u32).to_le_bytes());
            out.extend_from_slice(&decl.universe.to_le_bytes());
            out.extend_from_slice(&(decl.ctors.len() as u32).to_le_bytes());

            for (mult, p_ty) in &decl.param_tys {
                out.push(*mult as u8);
                let p_bytes = p_ty.to_checked_canonical_bytes()?;
                out.extend_from_slice(&(p_bytes.len() as u32).to_le_bytes());
                out.extend_from_slice(&p_bytes);
            }
            for idx_ty in &decl.index_tys {
                let i_bytes = idx_ty.to_checked_canonical_bytes()?;
                out.extend_from_slice(&(i_bytes.len() as u32).to_le_bytes());
                out.extend_from_slice(&i_bytes);
            }
            for ctor in &decl.ctors {
                if ctor.fields.len() > MAX_CTOR_ARGS as usize
                    || ctor.ret_indices.len() != decl.index_tys.len()
                {
                    return Err(CasError::InvalidEncoding);
                }
                out.extend_from_slice(&(ctor.fields.len() as u32).to_le_bytes());
                for field in &ctor.fields {
                    out.push(field.mult as u8);
                    out.push(u8::from(field.is_recursive));
                    let f_bytes = field.ty.to_checked_canonical_bytes()?;
                    out.extend_from_slice(&(f_bytes.len() as u32).to_le_bytes());
                    out.extend_from_slice(&f_bytes);
                }
                for ret_idx in &ctor.ret_indices {
                    let r_bytes = ret_idx.to_checked_canonical_bytes()?;
                    out.extend_from_slice(&(r_bytes.len() as u32).to_le_bytes());
                    out.extend_from_slice(&r_bytes);
                }
            }
        }
        Ok(())
    }

    fn decode_canonical(input: &[u8]) -> Result<Self, CasError> {
        let mut pos: usize;
        let read_u8 = |p: &mut usize| -> Result<u8, CasError> {
            if *p >= input.len() {
                return Err(CasError::InvalidEncoding);
            }
            let b = input[*p];
            *p += 1;
            Ok(b)
        };
        let read_u32 = |p: &mut usize| -> Result<u32, CasError> {
            if input.len().saturating_sub(*p) < 4 {
                return Err(CasError::InvalidEncoding);
            }
            let mut buf = [0u8; 4];
            buf.copy_from_slice(&input[*p..*p + 4]);
            *p += 4;
            Ok(u32::from_le_bytes(buf))
        };
        let read_term = |p: &mut usize| -> Result<Term, CasError> {
            let len = read_u32(p)? as usize;
            if input.len().saturating_sub(*p) < len {
                return Err(CasError::InvalidEncoding);
            }
            let term = Term::decode_canonical_in_block(&input[*p..*p + len])?;
            *p += len;
            Ok(term)
        };

        if input.len() < 8 || &input[0..4] != INDUCTIVE_MAGIC {
            return Err(CasError::InvalidEncoding);
        }
        pos = 4;
        let num_decls = read_u32(&mut pos)?;
        if num_decls == 0 || num_decls > MAX_IND_ARITY {
            return Err(CasError::InvalidEncoding);
        }

        let mut decls = Vec::with_capacity(num_decls as usize);
        for _ in 0..num_decls {
            let num_params = read_u32(&mut pos)?;
            let num_indices = read_u32(&mut pos)?;
            let universe = read_u32(&mut pos)?;
            let num_ctors = read_u32(&mut pos)?;
            if num_params > MAX_IND_ARITY
                || num_indices > MAX_IND_ARITY
                || num_ctors > MAX_IND_ARITY
            {
                return Err(CasError::InvalidEncoding);
            }

            let mut param_tys = Vec::with_capacity(num_params as usize);
            for _ in 0..num_params {
                let mult = Multiplicity::from_tag(read_u8(&mut pos)?)?;
                let ty = read_term(&mut pos)?;
                param_tys.push((mult, ty));
            }

            let mut index_tys = Vec::with_capacity(num_indices as usize);
            for _ in 0..num_indices {
                index_tys.push(read_term(&mut pos)?);
            }

            let mut ctors = Vec::with_capacity(num_ctors as usize);
            for _ in 0..num_ctors {
                let num_fields = read_u32(&mut pos)?;
                if num_fields > MAX_CTOR_ARGS {
                    return Err(CasError::InvalidEncoding);
                }
                let mut fields = Vec::with_capacity(num_fields as usize);
                for _ in 0..num_fields {
                    let mult = Multiplicity::from_tag(read_u8(&mut pos)?)?;
                    let rec_flag = match read_u8(&mut pos)? {
                        0 => false,
                        1 => true,
                        _ => return Err(CasError::InvalidEncoding),
                    };
                    let ty = read_term(&mut pos)?;
                    fields.push(CtorField {
                        mult,
                        ty,
                        is_recursive: rec_flag,
                    });
                }
                let mut ret_indices = Vec::with_capacity(num_indices as usize);
                for _ in 0..num_indices {
                    ret_indices.push(read_term(&mut pos)?);
                }
                ctors.push(CtorDecl {
                    fields,
                    ret_indices,
                });
            }

            decls.push(InductiveDecl {
                num_params,
                param_tys,
                index_tys,
                universe,
                ctors,
            });
        }

        if pos != input.len() {
            return Err(CasError::InvalidEncoding);
        }
        Ok(InductiveBlock { decls })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CasNode {
    Term(Term),
    Inductive(InductiveBlock),
}

impl CasNode {
    pub fn decode_any(bytes: &[u8]) -> Result<Self, CasError> {
        if bytes.starts_with(INDUCTIVE_MAGIC) {
            Ok(CasNode::Inductive(InductiveBlock::decode_canonical(bytes)?))
        } else {
            Ok(CasNode::Term(Term::decode_canonical(bytes)?))
        }
    }
}

#[derive(Debug)]
pub enum CasError {
    Io(io::Error),
    Db(String),
    InvalidEncoding,
    MissingCid(Cid32),
    MissingSymbol(String),
    HashMismatch { expected: Cid32, actual: Cid32 },

    InvalidInductiveBlock(String),

    InvalidVerifiedRecord,
}

impl From<io::Error> for CasError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// Accumulates content-addressed nodes, blobs, verification records, and DAG dependency edges
/// to be validated and committed in a single ACID `redb` transaction.
#[derive(Default)]
pub struct WriteBatch {
    pub nodes: Vec<(Cid32, Vec<u8>)>,
    pub blobs: Vec<(Cid32, Vec<u8>)>,
    pub verified: Vec<(Cid32, VerifiedNodeRecord)>,
    pub deps: Vec<(Cid32, Vec<Cid32>)>,
}

impl WriteBatch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_node(&mut self, canonical: Vec<u8>) -> Cid32 {
        let cid = Cid32::from_node_bytes(&canonical);
        self.nodes.push((cid, canonical));
        cid
    }

    /// Encodes `value` and queues it keyed by its full (non-erased) canonical hash so that
    /// semantically distinct terms with identical erased representations never collide.
    pub fn push_canonical_node<T: CanonicalEncode>(
        &mut self,
        value: &T,
    ) -> Result<Cid32, CasError> {
        let canonical = value.to_checked_canonical_bytes()?;
        let cid = Cid32::from_node_bytes(&canonical);
        self.nodes.push((cid, canonical));
        Ok(cid)
    }

    pub fn push_blob(&mut self, bytes: Vec<u8>) -> Cid32 {
        let cid = Cid32::from_blob_bytes(&bytes);
        self.blobs.push((cid, bytes));
        cid
    }

    pub fn push_inductive_block(&mut self, block: &InductiveBlock) -> Result<Cid32, CasError> {
        let canonical = block.to_checked_canonical_bytes()?;
        let cid = Cid32::from_inductive_bytes(&canonical);
        self.nodes.push((cid, canonical));
        Ok(cid)
    }
}

#[derive(Default)]
pub struct Arena<T> {
    items: Vec<T>,
    cid_cache: HashMap<u32, Cid32>,
}

impl<T> Arena<T> {
    pub fn new() -> Self {
        Self {
            items: Vec::new(),
            cid_cache: HashMap::new(),
        }
    }

    pub fn alloc(&mut self, item: T) -> u32 {
        let idx = self.items.len() as u32;
        self.items.push(item);
        idx
    }

    pub fn get(&self, idx: u32) -> Option<&T> {
        self.items.get(idx as usize)
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn set_cid(&mut self, idx: u32, cid: Cid32) {
        if (idx as usize) < self.items.len() {
            self.cid_cache.insert(idx, cid);
        }
    }

    pub fn get_cid(&self, idx: u32) -> Option<Cid32> {
        self.cid_cache.get(&idx).copied()
    }
}

/// ACID-transactional Merkle Content-Addressed Store backed by `redb`.
pub struct CasStore {
    db: Database,
}

impl CasStore {
    pub fn open(path: &str) -> Result<Self, CasError> {
        let db = Database::create(path).map_err(|e| CasError::Db(e.to_string()))?;
        let txn = db.begin_write().map_err(|e| CasError::Db(e.to_string()))?;
        {
            let _ = txn
                .open_table(CAS_NODES)
                .map_err(|e| CasError::Db(e.to_string()))?;
            let _ = txn
                .open_table(CAS_BLOBS)
                .map_err(|e| CasError::Db(e.to_string()))?;
            let _ = txn
                .open_table(SYMBOLS)
                .map_err(|e| CasError::Db(e.to_string()))?;
            let _ = txn
                .open_table(VERIFIED_NODES)
                .map_err(|e| CasError::Db(e.to_string()))?;
            let _ = txn
                .open_table(DAG_DEPS)
                .map_err(|e| CasError::Db(e.to_string()))?;
        }
        txn.commit().map_err(|e| CasError::Db(e.to_string()))?;
        Ok(Self { db })
    }

    /// Cryptographically and structurally validates all nodes, blobs, inductive blocks, and
    /// `VerifiedNodeRecord` bindings before opening a write transaction.
    fn validate_batch(&self, batch: &WriteBatch) -> Result<(), CasError> {
        let mut batch_terms: HashMap<Cid32, Term> = HashMap::new();

        for (cid, bytes) in &batch.nodes {
            if bytes.starts_with(INDUCTIVE_MAGIC) {
                let actual = Cid32::from_inductive_bytes(bytes);
                if actual != *cid {
                    return Err(CasError::HashMismatch {
                        expected: *cid,
                        actual,
                    });
                }
                let block = InductiveBlock::decode_canonical(bytes)?;
                if block.to_checked_canonical_bytes()? != *bytes {
                    return Err(CasError::InvalidEncoding);
                }
                crate::kernel::validate_inductive_block(&block, Some(self))
                    .map_err(|e| CasError::InvalidInductiveBlock(format!("{e:?}")))?;
            } else {
                let actual = Cid32::from_node_bytes(bytes);
                if actual != *cid {
                    return Err(CasError::HashMismatch {
                        expected: *cid,
                        actual,
                    });
                }
                let term = Term::decode_canonical(bytes)?;
                if term.to_checked_canonical_bytes()? != *bytes {
                    return Err(CasError::InvalidEncoding);
                }
                batch_terms.insert(*cid, term);
            }
        }

        for (cid, bytes) in &batch.blobs {
            let actual = Cid32::from_blob_bytes(bytes);
            if actual != *cid {
                return Err(CasError::HashMismatch {
                    expected: *cid,
                    actual,
                });
            }
        }

        for (full_hash, rec) in &batch.verified {
            let term = match batch_terms.get(full_hash) {
                Some(t) => t.clone(),
                None => {
                    let raw = self.get_node_raw_bytes(*full_hash)?;
                    if raw.starts_with(INDUCTIVE_MAGIC) {
                        return Err(CasError::InvalidVerifiedRecord);
                    }
                    let actual = Cid32::from_node_bytes(&raw);
                    if actual != *full_hash {
                        return Err(CasError::HashMismatch {
                            expected: *full_hash,
                            actual,
                        });
                    }
                    Term::decode_canonical(&raw)?
                }
            };
            let erased = Cid32::from_node_bytes(&term.to_erased_cid_bytes()?);
            if erased != rec.erased_cid {
                return Err(CasError::InvalidVerifiedRecord);
            }
            let ty = Term::decode_canonical(&rec.inferred_ty_bytes)?;
            if ty.to_checked_canonical_bytes()? != rec.inferred_ty_bytes {
                return Err(CasError::InvalidEncoding);
            }
        }

        Ok(())
    }

    pub fn commit_batch(&self, batch: WriteBatch) -> Result<(), CasError> {
        self.validate_batch(&batch)?;

        let txn = self
            .db
            .begin_write()
            .map_err(|e| CasError::Db(e.to_string()))?;
        {
            let mut nodes = txn
                .open_table(CAS_NODES)
                .map_err(|e| CasError::Db(e.to_string()))?;
            let mut verified = txn
                .open_table(VERIFIED_NODES)
                .map_err(|e| CasError::Db(e.to_string()))?;

            for (cid, bytes) in &batch.nodes {
                if let Some(existing_guard) =
                    nodes.get(cid.0).map_err(|e| CasError::Db(e.to_string()))?
                {
                    if existing_guard.value() != bytes.as_slice() {
                        let actual = Cid32::from_node_bytes(existing_guard.value());
                        return Err(CasError::HashMismatch {
                            expected: *cid,
                            actual,
                        });
                    }
                    continue;
                }
                nodes
                    .insert(cid.0, bytes.as_slice())
                    .map_err(|e| CasError::Db(e.to_string()))?;
            }

            let mut blobs = txn
                .open_table(CAS_BLOBS)
                .map_err(|e| CasError::Db(e.to_string()))?;
            for (cid, bytes) in &batch.blobs {
                blobs
                    .insert(cid.0, bytes.as_slice())
                    .map_err(|e| CasError::Db(e.to_string()))?;
            }

            for (full_hash, rec) in &batch.verified {
                let mut rec = rec.clone();
                if let Some(old) = verified
                    .get(full_hash.0)
                    .map_err(|e| CasError::Db(e.to_string()))?
                {
                    if let Ok(old_rec) = VerifiedNodeRecord::from_bytes(old.value()) {
                        if old_rec.erased_cid == rec.erased_cid
                            && old_rec.inferred_ty_bytes == rec.inferred_ty_bytes
                        {
                            rec.flags |= old_rec.flags;
                        }
                    }
                }
                let encoded = rec.to_bytes();
                verified
                    .insert(full_hash.0, encoded.as_slice())
                    .map_err(|e| CasError::Db(e.to_string()))?;
            }

            let mut deps_tbl = txn
                .open_table(DAG_DEPS)
                .map_err(|e| CasError::Db(e.to_string()))?;
            for (parent_cid, children) in &batch.deps {
                let mut flat = Vec::with_capacity(children.len() * 32);
                for child in children {
                    flat.extend_from_slice(&child.0);
                }
                deps_tbl
                    .insert(parent_cid.0, flat.as_slice())
                    .map_err(|e| CasError::Db(e.to_string()))?;
            }
        }
        txn.commit().map_err(|e| CasError::Db(e.to_string()))?;
        Ok(())
    }

    pub fn get_node_raw_bytes(&self, cid: Cid32) -> Result<Vec<u8>, CasError> {
        let txn = self
            .db
            .begin_read()
            .map_err(|e| CasError::Db(e.to_string()))?;
        let table = txn
            .open_table(CAS_NODES)
            .map_err(|e| CasError::Db(e.to_string()))?;
        let guard = table
            .get(cid.0)
            .map_err(|e| CasError::Db(e.to_string()))?
            .ok_or(CasError::MissingCid(cid))?;
        Ok(guard.value().to_vec())
    }

    pub fn get_node_bytes(&self, cid: Cid32) -> Result<Vec<u8>, CasError> {
        let bytes = self.get_node_raw_bytes(cid)?;
        let actual = Cid32::from_node_bytes(&bytes);
        if actual != cid {
            return Err(CasError::HashMismatch {
                expected: cid,
                actual,
            });
        }
        Ok(bytes)
    }

    pub fn get_node<T: CanonicalEncode>(&self, cid: Cid32) -> Result<T, CasError> {
        let bytes = self.get_node_bytes(cid)?;
        T::decode_canonical(&bytes)
    }

    pub fn get_inductive_block(&self, cid: Cid32) -> Result<InductiveBlock, CasError> {
        let bytes = self.get_node_raw_bytes(cid)?;
        let actual = Cid32::from_inductive_bytes(&bytes);
        if actual != cid {
            return Err(CasError::HashMismatch {
                expected: cid,
                actual,
            });
        }
        InductiveBlock::decode_canonical(&bytes)
    }

    pub fn get_blob_bytes(&self, cid: Cid32) -> Result<Vec<u8>, CasError> {
        let txn = self
            .db
            .begin_read()
            .map_err(|e| CasError::Db(e.to_string()))?;
        let table = txn
            .open_table(CAS_BLOBS)
            .map_err(|e| CasError::Db(e.to_string()))?;
        let guard = table
            .get(cid.0)
            .map_err(|e| CasError::Db(e.to_string()))?
            .ok_or(CasError::MissingCid(cid))?;
        let bytes = guard.value().to_vec();
        let actual = Cid32::from_blob_bytes(&bytes);
        if actual != cid {
            return Err(CasError::HashMismatch {
                expected: cid,
                actual,
            });
        }
        Ok(bytes)
    }

    pub fn set_symbol(&self, name: &str, cid: Cid32) -> Result<(), CasError> {
        let txn = self
            .db
            .begin_write()
            .map_err(|e| CasError::Db(e.to_string()))?;
        {
            let mut symbols = txn
                .open_table(SYMBOLS)
                .map_err(|e| CasError::Db(e.to_string()))?;
            symbols
                .insert(name, cid.0)
                .map_err(|e| CasError::Db(e.to_string()))?;
        }
        txn.commit().map_err(|e| CasError::Db(e.to_string()))?;
        Ok(())
    }

    pub fn get_symbol(&self, name: &str) -> Result<Cid32, CasError> {
        let txn = self
            .db
            .begin_read()
            .map_err(|e| CasError::Db(e.to_string()))?;
        let symbols = txn
            .open_table(SYMBOLS)
            .map_err(|e| CasError::Db(e.to_string()))?;
        let guard = symbols
            .get(name)
            .map_err(|e| CasError::Db(e.to_string()))?
            .ok_or_else(|| CasError::MissingSymbol(name.to_owned()))?;
        Ok(Cid32(guard.value()))
    }

    pub fn remove_symbol(&self, name: &str) -> Result<Option<Cid32>, CasError> {
        let txn = self
            .db
            .begin_write()
            .map_err(|e| CasError::Db(e.to_string()))?;
        let prev = {
            let mut symbols = txn
                .open_table(SYMBOLS)
                .map_err(|e| CasError::Db(e.to_string()))?;
            let removed = symbols
                .remove(name)
                .map_err(|e| CasError::Db(e.to_string()))?
                .map(|guard| Cid32(guard.value()));
            removed
        };
        txn.commit().map_err(|e| CasError::Db(e.to_string()))?;
        Ok(prev)
    }

    pub fn list_symbols(&self) -> Result<Vec<(String, Cid32)>, CasError> {
        let txn = self
            .db
            .begin_read()
            .map_err(|e| CasError::Db(e.to_string()))?;
        let symbols = txn
            .open_table(SYMBOLS)
            .map_err(|e| CasError::Db(e.to_string()))?;
        let mut out = Vec::new();
        for entry in symbols.iter().map_err(|e| CasError::Db(e.to_string()))? {
            let (k, v) = entry.map_err(|e| CasError::Db(e.to_string()))?;
            out.push((k.value().to_owned(), Cid32(v.value())));
        }
        Ok(out)
    }

    /// Queries `VERIFIED_NODES` for `cid`, verifying raw node hash integrity, `FLAG_CLOSED_TERM`,
    /// and `FLAG_COMPUTATIONAL_VERIFIED` whenever `req_mult != Multiplicity::Zero`.
    pub fn lookup_verified_type<T: CanonicalEncode>(
        &self,
        cid: Cid32,
        req_mult: Multiplicity,
    ) -> Result<Option<T>, CasError> {
        let raw_bytes = self.get_node_raw_bytes(cid)?;
        if raw_bytes.starts_with(INDUCTIVE_MAGIC) {
            return Ok(None);
        }
        let full_hash = Cid32::from_node_bytes(&raw_bytes);
        if full_hash != cid {
            return Err(CasError::HashMismatch {
                expected: cid,
                actual: full_hash,
            });
        }

        let txn = self
            .db
            .begin_read()
            .map_err(|e| CasError::Db(e.to_string()))?;
        let table = txn
            .open_table(VERIFIED_NODES)
            .map_err(|e| CasError::Db(e.to_string()))?;
        let Some(guard) = table
            .get(full_hash.0)
            .map_err(|e| CasError::Db(e.to_string()))?
        else {
            return Ok(None);
        };

        let rec = VerifiedNodeRecord::from_bytes(guard.value())?;
        if (rec.flags & FLAG_CLOSED_TERM) == 0 {
            return Ok(None);
        }
        if !matches!(req_mult, Multiplicity::Zero) && (rec.flags & FLAG_COMPUTATIONAL_VERIFIED) == 0
        {
            return Ok(None);
        }
        let node = T::decode_canonical(&raw_bytes)?;
        let erased = Cid32::from_node_bytes(&node.to_erased_cid_bytes()?);
        if rec.erased_cid != erased {
            return Ok(None);
        }
        let ty = T::decode_canonical(&rec.inferred_ty_bytes)?;
        Ok(Some(ty))
    }

    pub fn get_dag_deps(&self, cid: Cid32) -> Result<Option<Vec<Cid32>>, CasError> {
        let txn = self
            .db
            .begin_read()
            .map_err(|e| CasError::Db(e.to_string()))?;
        let table = txn
            .open_table(DAG_DEPS)
            .map_err(|e| CasError::Db(e.to_string()))?;
        let Some(guard) = table.get(cid.0).map_err(|e| CasError::Db(e.to_string()))? else {
            return Ok(None);
        };
        let bytes = guard.value();
        if bytes.len() % 32 != 0 {
            return Err(CasError::InvalidEncoding);
        }
        let mut out = Vec::with_capacity(bytes.len() / 32);
        for chunk in bytes.chunks_exact(32) {
            let mut buf = [0u8; 32];
            buf.copy_from_slice(chunk);
            out.push(Cid32(buf));
        }
        Ok(Some(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::term::{MAX_TERM_DEPTH, Multiplicity, Term, TermRef};
    use proptest::prelude::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_cas_db(label: &str) -> String {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        std::env::temp_dir()
            .join(format!("axolotl_cas_{label}_{nanos}.redb"))
            .to_string_lossy()
            .into_owned()
    }

    #[test]
    fn test_cas_happy_path_exhaustive_all_tables_and_arenas() {
        let sample_payload = b"axolotl_domain_check";
        let node_cid = Cid32::from_node_bytes(sample_payload);
        let blob_cid = Cid32::from_blob_bytes(sample_payload);
        assert_ne!(node_cid, blob_cid);

        let rec = VerifiedNodeRecord {
            erased_cid: node_cid,
            inferred_ty_bytes: Term::NatTy.to_checked_canonical_bytes().unwrap(),
            flags: FLAG_CLOSED_TERM,
        };
        let rec_bytes = rec.to_bytes();
        let rec_decoded = VerifiedNodeRecord::from_bytes(&rec_bytes).unwrap();
        assert_eq!(rec_decoded, rec);

        let mut arena: Arena<Term> = Arena::new();
        assert!(arena.is_empty());
        assert_eq!(arena.len(), 0);
        let idx0 = arena.alloc(Term::NatZero);
        let idx1 = arena.alloc(Term::BoolTrue);
        assert!(!arena.is_empty());
        assert_eq!(arena.len(), 2);
        assert_eq!(arena.get(idx0), Some(&Term::NatZero));
        assert_eq!(arena.get(idx1), Some(&Term::BoolTrue));
        assert_eq!(arena.get(99), None);
        assert_eq!(arena.get_cid(idx0), None);
        arena.set_cid(idx0, node_cid);
        arena.set_cid(999, blob_cid);
        assert_eq!(arena.get_cid(idx0), Some(node_cid));
        assert_eq!(arena.get_cid(999), None);

        let db_path = unique_cas_db("happy_exhaustive");
        let store = CasStore::open(&db_path).unwrap();

        let mut batch = WriteBatch::new();
        let raw_leaf_bytes = Term::BoolTrue.to_checked_canonical_bytes().unwrap();
        let raw_leaf_cid = batch.push_node(raw_leaf_bytes.clone());

        let poly_term = Term::App {
            mult: Multiplicity::Zero,
            func: Box::new(Term::Lam {
                mult: Multiplicity::Zero,
                domain: Box::new(Term::Universe(0)),
                body: Box::new(Term::External(TermRef(raw_leaf_cid))),
            }),
            arg: Box::new(Term::NatTy),
        };
        let erased_cid = batch.push_canonical_node(&poly_term).unwrap();
        let secondary_erased = Cid32::from_node_bytes(&poly_term.to_erased_cid_bytes().unwrap());

        let blob_data = b"conteudo_binario_verificado".to_vec();
        let stored_blob_cid = batch.push_blob(blob_data.clone());

        let poly_raw = poly_term.to_checked_canonical_bytes().unwrap();
        let poly_full_hash = Cid32::from_node_bytes(&poly_raw);
        batch.verified.push((
            poly_full_hash,
            VerifiedNodeRecord {
                erased_cid: secondary_erased,
                inferred_ty_bytes: Term::BoolTy.to_checked_canonical_bytes().unwrap(),
                flags: FLAG_CLOSED_TERM | FLAG_COMPUTATIONAL_VERIFIED,
            },
        ));
        batch.deps.push((erased_cid, vec![raw_leaf_cid]));

        store.commit_batch(batch).unwrap();

        assert_eq!(store.get_node_bytes(raw_leaf_cid).unwrap(), raw_leaf_bytes);
        assert_eq!(
            store.get_node::<Term>(raw_leaf_cid).unwrap(),
            Term::BoolTrue
        );
        assert_eq!(store.get_node_raw_bytes(erased_cid).unwrap(), poly_raw);
        assert_eq!(store.get_node::<Term>(erased_cid).unwrap(), poly_term);
        assert_eq!(store.get_blob_bytes(stored_blob_cid).unwrap(), blob_data);
        assert_eq!(
            store
                .lookup_verified_type::<Term>(erased_cid, Multiplicity::One)
                .unwrap(),
            Some(Term::BoolTy)
        );
        assert_eq!(erased_cid, poly_full_hash);
        assert_eq!(
            store.get_dag_deps(erased_cid).unwrap(),
            Some(vec![raw_leaf_cid])
        );
        assert_eq!(store.get_dag_deps(raw_leaf_cid).unwrap(), None);

        store.set_symbol("leaf_bool", raw_leaf_cid).unwrap();
        store.set_symbol("poly_root", erased_cid).unwrap();
        assert_eq!(store.get_symbol("leaf_bool").unwrap(), raw_leaf_cid);
        assert_eq!(store.get_symbol("poly_root").unwrap(), erased_cid);

        let listed = store.list_symbols().unwrap();
        assert_eq!(listed.len(), 2);
        assert!(listed.contains(&("leaf_bool".to_owned(), raw_leaf_cid)));
        assert!(listed.contains(&("poly_root".to_owned(), erased_cid)));

        let removed = store.remove_symbol("leaf_bool").unwrap();
        assert_eq!(removed, Some(raw_leaf_cid));
        assert_eq!(store.remove_symbol("leaf_bool").unwrap(), None);
        assert_eq!(store.list_symbols().unwrap().len(), 1);

        let _ = std::fs::remove_file(db_path);
    }

    #[test]
    fn test_cas_corruption_missing_cids_and_encoding_edge_cases() {
        assert!(matches!(
            VerifiedNodeRecord::from_bytes(&[0u8; 36]),
            Err(CasError::InvalidEncoding)
        ));
        let mut bad_len = vec![0u8; 37];
        bad_len[33..37].copy_from_slice(&10u32.to_le_bytes());
        assert!(matches!(
            VerifiedNodeRecord::from_bytes(&bad_len),
            Err(CasError::InvalidEncoding)
        ));

        let handle = std::thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(|| {
                let mut deep = Term::NatZero;
                for _ in 0..=(MAX_TERM_DEPTH + 1) {
                    deep = Term::NatSucc(Box::new(deep));
                }
                let mut buf = vec![0xAA, 0xBB];
                deep.encode_canonical(&mut buf);
                assert!(buf.is_empty());
            })
            .unwrap();
        handle.join().unwrap();

        let db_path = unique_cas_db("edge_corruption");
        let store = CasStore::open(&db_path).unwrap();

        let fake_cid = Cid32([0x99; 32]);
        assert!(matches!(
            store.get_node_raw_bytes(fake_cid),
            Err(CasError::MissingCid(c)) if c == fake_cid
        ));
        assert!(matches!(
            store.get_blob_bytes(fake_cid),
            Err(CasError::MissingCid(c)) if c == fake_cid
        ));
        assert!(matches!(
            store.get_symbol("inexistente"),
            Err(CasError::MissingSymbol(_))
        ));

        let mut bad_batch = WriteBatch::new();
        bad_batch
            .blobs
            .push((fake_cid, b"dados_adulterados".to_vec()));
        assert!(matches!(
            store.commit_batch(bad_batch),
            Err(CasError::HashMismatch { .. })
        ));
        let mut bad_batch = WriteBatch::new();
        bad_batch.nodes.push((
            fake_cid,
            Term::BoolFalse.to_checked_canonical_bytes().unwrap(),
        ));
        assert!(matches!(
            store.commit_batch(bad_batch),
            Err(CasError::HashMismatch { .. })
        ));

        let txn = store.db.begin_write().unwrap();
        {
            let mut blobs = txn.open_table(CAS_BLOBS).unwrap();
            blobs
                .insert(fake_cid.0, b"dados_adulterados".as_slice())
                .unwrap();
            let mut nodes = txn.open_table(CAS_NODES).unwrap();
            nodes
                .insert(
                    fake_cid.0,
                    Term::BoolFalse
                        .to_checked_canonical_bytes()
                        .unwrap()
                        .as_slice(),
                )
                .unwrap();
        }
        txn.commit().unwrap();

        assert!(matches!(
            store.get_blob_bytes(fake_cid),
            Err(CasError::HashMismatch { expected, .. }) if expected == fake_cid
        ));
        assert!(matches!(
            store.get_node_bytes(fake_cid),
            Err(CasError::HashMismatch { expected, .. }) if expected == fake_cid
        ));
        assert!(matches!(
            store.get_node::<Term>(fake_cid),
            Err(CasError::HashMismatch { expected, .. }) if expected == fake_cid
        ));

        let txn = store.db.begin_write().unwrap();
        {
            let mut deps_tbl = txn.open_table(DAG_DEPS).unwrap();
            deps_tbl
                .insert(fake_cid.0, [0x11u8; 17].as_slice())
                .unwrap();
        }
        txn.commit().unwrap();
        assert!(matches!(
            store.get_dag_deps(fake_cid),
            Err(CasError::InvalidEncoding)
        ));

        let _ = std::fs::remove_file(db_path);
    }
    proptest! {
        #![proptest_config(ProptestConfig { cases: 64, ..ProptestConfig::default() })]

        #[test]
        fn prop_cas_verified_record_roundtrip_and_domain_separation(
            cid_bytes in any::<[u8; 32]>(),
            flags in any::<u8>(),
            ty_bytes in prop::collection::vec(any::<u8>(), 0..512),
            raw_fuzz in prop::collection::vec(any::<u8>(), 0..256),
        ) {

            prop_assert_ne!(
                Cid32::from_node_bytes(&ty_bytes),
                Cid32::from_blob_bytes(&ty_bytes)
            );


            let rec = VerifiedNodeRecord {
                erased_cid: Cid32(cid_bytes),
                inferred_ty_bytes: ty_bytes,
                flags,
            };
            let encoded = rec.to_bytes();
            let decoded = VerifiedNodeRecord::from_bytes(&encoded)
                .map_err(|e| TestCaseError::fail(format!("decode falhou: {e:?}")))?;
            prop_assert_eq!(decoded, rec);


            if let Ok(parsed) = VerifiedNodeRecord::from_bytes(&raw_fuzz) {
                prop_assert_eq!(parsed.to_bytes(), raw_fuzz);
            }
        }
    }

    #[test]
    fn test_cas_boundaries_empty_large_blobs_unicode_symbols_and_invalid_paths() {
        assert!(matches!(
            CasStore::open("/nao_existe_diretorio_axolotl_99999/test.redb"),
            Err(CasError::Db(_))
        ));

        let db_path = unique_cas_db("boundaries");
        let store = CasStore::open(&db_path).unwrap();

        store.commit_batch(WriteBatch::new()).unwrap();

        let mut batch = WriteBatch::new();
        let empty_blob_cid = batch.push_blob(Vec::new());
        let large_blob = vec![0x5A; 2 * 1024 * 1024];
        let large_blob_cid = batch.push_blob(large_blob.clone());

        let anchor_cid = batch.push_node(Term::NatZero.to_checked_canonical_bytes().unwrap());
        let many_deps: Vec<Cid32> = (0..60u8).map(|i| Cid32([i; 32])).collect();
        batch.deps.push((empty_blob_cid, Vec::new()));
        batch.deps.push((anchor_cid, many_deps.clone()));
        store.commit_batch(batch).unwrap();

        assert_eq!(
            store.get_blob_bytes(empty_blob_cid).unwrap(),
            Vec::<u8>::new()
        );
        assert_eq!(store.get_blob_bytes(large_blob_cid).unwrap(), large_blob);
        assert_eq!(
            store.get_dag_deps(empty_blob_cid).unwrap(),
            Some(Vec::new())
        );
        assert_eq!(store.get_dag_deps(anchor_cid).unwrap(), Some(many_deps));

        store.set_symbol("", anchor_cid).unwrap();
        store.set_symbol("módulo/λ_αβγ_🦎", large_blob_cid).unwrap();
        assert_eq!(store.get_symbol("").unwrap(), anchor_cid);
        assert_eq!(store.get_symbol("módulo/λ_αβγ_🦎").unwrap(), large_blob_cid);
        assert_eq!(store.list_symbols().unwrap().len(), 2);

        let mut overflow_rec = vec![0u8; 37];
        overflow_rec[33..37].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            VerifiedNodeRecord::from_bytes(&overflow_rec),
            Err(CasError::InvalidEncoding)
        ));

        let _ = std::fs::remove_file(db_path);
    }

    #[test]
    fn test_cas_mvcc_concurrent_readers_and_symbol_contention() {
        use std::sync::Arc;
        use std::thread;

        let db_path = unique_cas_db("mvcc_contention");
        let store = Arc::new(CasStore::open(&db_path).unwrap());

        let initial_cid = {
            let mut b = WriteBatch::new();
            let c = b.push_node(Term::BoolTrue.to_checked_canonical_bytes().unwrap());
            store.commit_batch(b).unwrap();
            store.set_symbol("shared_head", c).unwrap();
            c
        };

        let mut handles = Vec::new();

        for w in 0..4usize {
            let st = Arc::clone(&store);
            handles.push(thread::spawn(move || {
                for step in 0..20usize {
                    let mut b = WriteBatch::new();
                    let payload = format!("worker_{w}_step_{step}").into_bytes();
                    let bcid = b.push_blob(payload);
                    st.commit_batch(b).unwrap();
                    st.set_symbol("shared_head", bcid).unwrap();
                }
            }));
        }

        for _ in 0..4usize {
            let st = Arc::clone(&store);
            handles.push(thread::spawn(move || {
                for _ in 0..40usize {
                    let head = st.get_symbol("shared_head").unwrap();
                    if head != initial_cid {
                        let data = st.get_blob_bytes(head).unwrap();
                        assert!(data.starts_with(b"worker_"));
                    }
                    let syms = st.list_symbols().unwrap();
                    assert_eq!(syms.len(), 1);
                }
            }));
        }

        for h in handles {
            h.join().expect("thread MVCC falhou");
        }

        let _ = std::fs::remove_file(db_path);
    }

    #[test]
    fn test_f4_distinct_terms_with_same_erased_hash_do_not_collide() {
        let u_empty = Term::App {
            mult: Multiplicity::Zero,
            func: Box::new(Term::Lam {
                mult: Multiplicity::Zero,
                domain: Box::new(Term::Universe(0)),
                body: Box::new(Term::Var(0)),
            }),
            arg: Box::new(Term::EmptyTy),
        };
        let u_unit = Term::App {
            mult: Multiplicity::Zero,
            func: Box::new(Term::Lam {
                mult: Multiplicity::Zero,
                domain: Box::new(Term::Universe(0)),
                body: Box::new(Term::Var(0)),
            }),
            arg: Box::new(Term::UnitTy),
        };

        assert_eq!(
            u_empty.to_erased_cid_bytes().unwrap(),
            u_unit.to_erased_cid_bytes().unwrap()
        );
        let db_path = unique_cas_db("f4_collision");
        let store = CasStore::open(&db_path).unwrap();
        let mut b = WriteBatch::new();
        let c1 = b.push_canonical_node(&u_empty).unwrap();
        let c2 = b.push_canonical_node(&u_unit).unwrap();
        assert_ne!(c1, c2);
        store.commit_batch(b).unwrap();
        assert_eq!(store.get_node::<Term>(c1).unwrap(), u_empty);
        assert_eq!(store.get_node::<Term>(c2).unwrap(), u_unit);
        let _ = std::fs::remove_file(db_path);
    }

    #[test]
    fn test_f6_zero_verified_record_does_not_satisfy_computational_lookup() {
        let t = Term::Lam {
            mult: Multiplicity::One,
            domain: Box::new(Term::WorldTy),
            body: Box::new(Term::NatZero),
        };
        let db_path = unique_cas_db("f6_flags");
        let store = CasStore::open(&db_path).unwrap();
        let mut b = WriteBatch::new();
        let cid = b.push_canonical_node(&t).unwrap();
        b.verified.push((
            cid,
            VerifiedNodeRecord {
                erased_cid: Cid32::from_node_bytes(&t.to_erased_cid_bytes().unwrap()),
                inferred_ty_bytes: Term::NatTy.to_checked_canonical_bytes().unwrap(),
                flags: FLAG_CLOSED_TERM,
            },
        ));
        store.commit_batch(b).unwrap();
        assert!(
            store
                .lookup_verified_type::<Term>(cid, Multiplicity::Zero)
                .unwrap()
                .is_some()
        );
        assert!(
            store
                .lookup_verified_type::<Term>(cid, Multiplicity::One)
                .unwrap()
                .is_none()
        );
        let _ = std::fs::remove_file(db_path);
    }

    #[test]
    fn test_f13_verified_record_overflow_and_forged_records() {
        let mut rec = vec![0u8; 37];
        rec[33..37].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            VerifiedNodeRecord::from_bytes(&rec),
            Err(CasError::InvalidEncoding)
        ));

        let db_path = unique_cas_db("f13_forged");
        let store = CasStore::open(&db_path).unwrap();
        let mut b = WriteBatch::new();
        let cid = b.push_node(Term::NatZero.to_checked_canonical_bytes().unwrap());
        b.verified.push((
            cid,
            VerifiedNodeRecord {
                erased_cid: Cid32([7; 32]),
                inferred_ty_bytes: Term::NatTy.to_checked_canonical_bytes().unwrap(),
                flags: FLAG_CLOSED_TERM | FLAG_COMPUTATIONAL_VERIFIED,
            },
        ));
        assert!(matches!(
            store.commit_batch(b),
            Err(CasError::InvalidVerifiedRecord)
        ));
        let _ = std::fs::remove_file(db_path);
    }
}
