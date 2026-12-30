//! Streaming rank cascade. A rank may hold only its own left operand.
use crate::{Algorithm, Error, Id, Result, Tokenizer, BASE, MAX_INPUT};
use std::collections::BTreeSet;

pub struct Stream<'a> {
    merges: &'a [(Id, Id)],
    starts: Vec<Vec<usize>>,
    held: BTreeSet<usize>,
    bytes: usize,
}

impl Tokenizer {
    pub fn stream(&self) -> Result<Stream<'_>> {
        if self.vocab.algorithm() != Algorithm::Bpe {
            return Err(Error::Incompatible);
        }
        let mut starts = vec![Vec::new(); self.vocab.size()];
        for (index, &(left, _)) in self.vocab.merges.iter().enumerate() {
            starts[left as usize].push(index);
        }
        Ok(Stream {
            merges: &self.vocab.merges,
            starts,
            held: BTreeSet::new(),
            bytes: 0,
        })
    }
}

impl Stream<'_> {
    pub fn feed(&mut self, chunk: &[u8]) -> Result<Vec<Id>> {
        if chunk.len() > MAX_INPUT - self.bytes {
            return Err(Error::Budget);
        }
        self.bytes += chunk.len();
        Ok(self.process(chunk, false))
    }

    /// Finish exactly once. End of input releases every pending left operand.
    pub fn finish(mut self) -> Vec<Id> {
        self.process(&[], true)
    }

    pub fn pending_ranks(&self) -> usize {
        self.held.len()
    }

    fn process(&mut self, chunk: &[u8], final_chunk: bool) -> Vec<Id> {
        let mut ids: Vec<Id> = chunk.iter().copied().map(Id::from).collect();
        let mut active = self.held.clone();
        let mut present = [false; 256];
        for &byte in chunk {
            if !present[byte as usize] {
                present[byte as usize] = true;
                active.extend(self.starts[byte as usize].iter().copied());
            }
        }
        while let Some(index) = active.pop_first() {
            if ids.is_empty() && !final_chunk {
                break;
            }
            let (left, right) = self.merges[index];
            let mut held = self.held.remove(&index);
            if !held && !ids.contains(&left) {
                continue;
            }
            let rank = (BASE + index) as Id;
            let mut out = Vec::with_capacity(ids.len() + usize::from(held));
            let mut emitted_left = false;
            let mut merged = false;
            for id in ids {
                if held {
                    held = false;
                    if id == right {
                        out.push(rank);
                        merged = true;
                        continue;
                    }
                    out.push(left);
                    emitted_left = true;
                }
                if id == left {
                    held = true;
                } else {
                    out.push(id);
                }
            }
            if held {
                if final_chunk {
                    out.push(left);
                    emitted_left = true;
                } else {
                    self.held.insert(index);
                }
            }
            // An older pending token can reappear on an otherwise empty flush.
            // Only downstream stages may consume data emitted at this rank.
            if emitted_left {
                active.extend(
                    self.starts[left as usize]
                        .iter()
                        .copied()
                        .filter(|&i| i > index),
                );
            }
            if merged {
                active.extend(self.starts[rank as usize].iter().copied());
            }
            ids = out;
        }
        ids
    }
}
