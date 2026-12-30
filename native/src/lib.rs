#![forbid(unsafe_code)]

mod batch;
mod bpe;
pub use batch::{MAX_BATCH_BYTES, MAX_RECORDS};
mod migrate;
pub use migrate::{ChangedPath, Compatibility, Diff, Migration};
mod stream;
pub use stream::Stream;
mod text;
mod unigram;
pub use text::{TextToken, TextView};
mod wire;
pub use wire::{Algorithm, Vocabulary};

pub const MAX_INPUT: usize = 262_144;
pub const MAX_PIECE: usize = 64;
pub const BASE: usize = 260;
pub const MAX_SIZE: usize = 4096;
pub type Id = u16;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Header,
    Integrity,
    Schema,
    Policy,
    Unicode,
    Derivation,
    Budget,
    InvalidId,
    Special,
    Incompatible,
}

pub type Result<T> = std::result::Result<T, Error>;

enum Engine {
    Bpe(bpe::Encoder),
    Unigram(unigram::Encoder),
}

pub struct Tokenizer {
    vocab: Vocabulary,
    engine: Engine,
}

impl Tokenizer {
    pub fn load(wire: &[u8]) -> Result<Self> {
        let vocab = Vocabulary::from_bytes(wire)?;
        let engine = match vocab.algorithm() {
            Algorithm::Bpe => Engine::Bpe(bpe::Encoder::new(&vocab)),
            Algorithm::Unigram => Engine::Unigram(unigram::Encoder::new(&vocab)),
        };
        Ok(Self { vocab, engine })
    }

    pub fn vocabulary(&self) -> &Vocabulary {
        &self.vocab
    }

    pub fn encode(&self, bytes: &[u8]) -> Result<Vec<Id>> {
        if bytes.len() > MAX_INPUT {
            return Err(Error::Budget);
        }
        Ok(match &self.engine {
            Engine::Bpe(encoder) => encoder.encode(bytes),
            Engine::Unigram(encoder) => encoder.encode(bytes),
        })
    }

    pub fn decode(&self, path: &[Id]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        for &token in path {
            let piece = self.vocab.piece(token)?;
            if out.len() + piece.len() > MAX_INPUT {
                return Err(Error::Budget);
            }
            out.extend_from_slice(piece);
        }
        Ok(out)
    }
}
