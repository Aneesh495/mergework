//! Stability of an ID prefix and validity of an encoded path are separate facts.
use crate::{Algorithm, Error, Id, Result, Tokenizer, Vocabulary};
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct Compatibility {
    pub old_size: usize,
    pub new_size: usize,
    pub preserved_prefix: usize,
    pub same_algorithm: bool,
    pub same_policy: bool,
    pub append_only: bool,
    pub identical: bool,
}

impl Vocabulary {
    pub fn compatibility(&self, target: &Self) -> Compatibility {
        let preserved_prefix = self
            .pieces
            .iter()
            .zip(&target.pieces)
            .take_while(|(a, b)| a == b)
            .count();
        let same_algorithm = self.algorithm == target.algorithm;
        let same_policy = self.policy == target.policy;
        let append_only = same_policy
            && same_algorithm
            && self.algorithm == Algorithm::Bpe
            && target.merges.starts_with(&self.merges);
        Compatibility {
            old_size: self.size(),
            new_size: target.size(),
            preserved_prefix,
            same_algorithm,
            same_policy,
            append_only,
            identical: self.fingerprint() == target.fingerprint(),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct ChangedPath {
    pub span: [usize; 2],
    pub before: Vec<Id>,
    pub after: Vec<Id>,
}

#[derive(Debug, Serialize)]
pub struct Diff {
    pub old: Vec<Id>,
    pub new: Vec<Id>,
    pub removed: Vec<usize>,
    pub added: Vec<usize>,
    pub paths: Vec<ChangedPath>,
    pub byte_equal: bool,
    pub reusable: bool,
}

#[derive(Debug, Serialize)]
pub struct Migration {
    pub diff: Diff,
    pub source_offsets: Vec<usize>,
    pub target_offsets: Vec<usize>,
    pub needs_repair: bool,
    pub compatibility: Compatibility,
}

impl Tokenizer {
    pub fn offsets(&self, ids: &[Id]) -> Result<Vec<usize>> {
        let mut cuts = vec![0];
        let mut cursor = 0;
        for &id in ids {
            cursor += self.vocab.piece(id)?.len();
            if cursor > crate::MAX_INPUT {
                return Err(Error::Budget);
            }
            cuts.push(cursor);
        }
        Ok(cuts)
    }

    pub fn compare(&self, target: &Self, raw: &[u8]) -> Result<Migration> {
        let old = self.encode(raw)?;
        let new = target.encode(raw)?;
        if self.decode(&old)? != raw || target.decode(&new)? != raw {
            return Err(Error::Integrity);
        }
        let compatibility = self.vocab.compatibility(&target.vocab);
        let reusable = compatibility.append_only && old == new;
        let a = self.offsets(&old)?;
        let b = target.offsets(&new)?;
        let mut paths = Vec::new();
        let mut removed = Vec::new();
        let mut added = Vec::new();
        let (mut i, mut j) = (1, 1);
        let (mut before, mut after) = (0, 0);
        while i < a.len() && j < b.len() {
            match a[i].cmp(&b[j]) {
                std::cmp::Ordering::Less => {
                    removed.push(a[i]);
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    added.push(b[j]);
                    j += 1;
                }
                std::cmp::Ordering::Equal => {
                    if old[before..i] != new[after..j] {
                        paths.push(ChangedPath {
                            span: [a[before], a[i]],
                            before: old[before..i].to_vec(),
                            after: new[after..j].to_vec(),
                        });
                    }
                    before = i;
                    after = j;
                    i += 1;
                    j += 1;
                }
            }
        }
        if i != a.len() || j != b.len() {
            return Err(Error::Integrity);
        }
        Ok(Migration {
            diff: Diff {
                old,
                new,
                removed,
                added,
                paths,
                byte_equal: true,
                reusable,
            },
            source_offsets: a,
            target_offsets: b,
            needs_repair: !reusable,
            compatibility,
        })
    }

    pub fn transduce(&self, target: &Self, ids: &[Id], reencode: bool) -> Result<Migration> {
        if !reencode && !self.vocab.compatibility(&target.vocab).append_only {
            return Err(Error::Incompatible);
        }
        let raw = self.decode(ids)?;
        let result = self.compare(target, &raw)?;
        if result.diff.old != ids {
            return Err(Error::Incompatible);
        }
        Ok(result)
    }
}
