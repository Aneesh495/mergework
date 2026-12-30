use crate::{Error, Id, Result, BASE, MAX_PIECE, MAX_SIZE};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;

const HEADER: usize = 10;
const TRAILER: usize = 32;
const MAX_WIRE: usize = 16 * 1024 * 1024;
pub(crate) const SPECIALS: [&str; 4] = ["<pad>", "<bos>", "<eos>", "<mask>"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Algorithm {
    Bpe,
    Unigram,
}

// Alphabetical field order matches the canonical Python writer.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Body {
    algorithm: Algorithm,
    merges: Vec<(Id, Id)>,
    pieces: Vec<String>,
    policy: String,
    specials: [String; 4],
    unicode: String,
    weights: Vec<u64>,
}

#[derive(Debug)]
pub struct Vocabulary {
    pub(crate) algorithm: Algorithm,
    pub(crate) pieces: Vec<Vec<u8>>,
    pub(crate) merges: Vec<(Id, Id)>,
    pub(crate) weights: Vec<u64>,
    pub(crate) policy: String,
    fingerprint: [u8; 32],
}

fn digit(value: u8) -> Result<u8> {
    match value {
        b'0'..=b'9' => Ok(value - b'0'),
        b'a'..=b'f' => Ok(value - b'a' + 10),
        _ => Err(Error::Schema),
    }
}

pub(crate) fn unhex(value: &str) -> Result<Vec<u8>> {
    if value.len() % 2 != 0 {
        return Err(Error::Schema);
    }
    value
        .as_bytes()
        .chunks_exact(2)
        .map(|pair| Ok(digit(pair[0])? * 16 + digit(pair[1])?))
        .collect()
}

fn parse_body(wire: &[u8]) -> Result<Body> {
    if wire.len() > MAX_WIRE {
        return Err(Error::Budget);
    }
    if wire.len() < HEADER + TRAILER || &wire[..6] != b"MWAB\x01\x00" {
        return Err(Error::Header);
    }
    let length = u32::from_le_bytes(wire[6..10].try_into().map_err(|_| Error::Header)?) as usize;
    let end = wire.len() - TRAILER;
    if length != end - HEADER {
        return Err(Error::Header);
    }
    if Sha256::digest(&wire[..end])[..] != wire[end..] {
        return Err(Error::Integrity);
    }
    let bytes = &wire[HEADER..end];
    let body: Body = serde_json::from_slice(bytes).map_err(|_| Error::Schema)?;
    if serde_json::to_vec(&body).map_err(|_| Error::Schema)? != bytes {
        return Err(Error::Schema);
    }
    if body.specials.iter().map(String::as_str).ne(SPECIALS)
        || body.unicode != "16.0.0"
        || !matches!(body.policy.as_str(), "identity" | "nfc")
    {
        return Err(Error::Policy);
    }
    Ok(body)
}

impl Vocabulary {
    pub fn from_bytes(wire: &[u8]) -> Result<Self> {
        let body = parse_body(wire)?;
        if body.pieces.len() > MAX_SIZE - BASE {
            return Err(Error::Budget);
        }
        let mut pieces: Vec<Vec<u8>> = (0..=255).map(|byte| vec![byte]).collect();
        pieces.resize(BASE, Vec::new());
        for hex in &body.pieces {
            if hex.is_empty() || hex.len() > 2 * MAX_PIECE {
                return Err(Error::Derivation);
            }
            pieces.push(unhex(hex)?);
        }
        let unique: HashSet<&[u8]> = pieces.iter().map(Vec::as_slice).collect();
        if unique.len() + 3 != pieces.len() {
            return Err(Error::Derivation);
        }
        let vocab = Self {
            algorithm: body.algorithm,
            pieces,
            merges: body.merges,
            weights: body.weights,
            policy: body.policy,
            fingerprint: Sha256::digest(wire).into(),
        };
        vocab.validate()?;
        Ok(vocab)
    }

    fn validate(&self) -> Result<()> {
        match self.algorithm {
            Algorithm::Bpe => {
                if self.merges.len() != self.pieces.len() - BASE || !self.weights.is_empty() {
                    return Err(Error::Schema);
                }
                for (i, &(a, b)) in self.merges.iter().enumerate() {
                    let rank = i + BASE;
                    let (left, right) = (a as usize, b as usize);
                    if left >= rank || right >= rank {
                        return Err(Error::Derivation);
                    }
                    let a = &self.pieces[left];
                    let b = &self.pieces[right];
                    if a.is_empty() || b.is_empty() || !a.iter().chain(b).eq(&self.pieces[rank]) {
                        return Err(Error::Derivation);
                    }
                }
            }
            Algorithm::Unigram => {
                if !self.merges.is_empty() || self.weights.len() != self.pieces.len() {
                    return Err(Error::Schema);
                }
                for (&weight, piece) in self.weights.iter().zip(&self.pieces) {
                    if (weight == 0) != piece.is_empty() || weight > 1_000_000_000_000 {
                        return Err(Error::Derivation);
                    }
                }
            }
        }
        Ok(())
    }

    pub fn algorithm(&self) -> Algorithm {
        self.algorithm
    }

    pub fn policy(&self) -> &str {
        &self.policy
    }

    pub fn size(&self) -> usize {
        self.pieces.len()
    }

    pub fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }

    pub fn piece(&self, id: Id) -> Result<&[u8]> {
        let piece = self.pieces.get(id as usize).ok_or(Error::InvalidId)?;
        if piece.is_empty() {
            return Err(Error::Special);
        }
        Ok(piece)
    }
}
