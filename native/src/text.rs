//! Strict text handling is a separate profile from raw byte segmentation.
use crate::{wire::SPECIALS, Error, Id, Result, Tokenizer, MAX_INPUT};
use serde::Serialize;
use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;

#[derive(Debug, Serialize)]
pub struct TextToken {
    pub id: Id,
    pub raw: [usize; 2],
    pub norm: [usize; 2],
    pub graphemes: [usize; 2],
    pub exact: bool,
}

#[derive(Debug, Serialize)]
pub struct TextView {
    pub normalized: String,
    pub clusters: Vec<[usize; 4]>,
    pub tokens: Vec<TextToken>,
    pub ids: Vec<Id>,
}

fn normalize(raw: &str, nfc: bool) -> Result<(String, Vec<[usize; 4]>)> {
    if raw.len() > MAX_INPUT {
        return Err(Error::Budget);
    }
    let mut normalized = String::with_capacity(raw.len());
    let mut spans = Vec::new();
    for (start, cluster) in raw.grapheme_indices(true) {
        let offset = normalized.len();
        if nfc {
            normalized.extend(cluster.nfc());
        } else {
            normalized.push_str(cluster);
        }
        if normalized.len() > MAX_INPUT {
            return Err(Error::Budget);
        }
        spans.push([start, start + cluster.len(), offset, normalized.len()]);
    }
    // Reject any projection that would disagree with whole-string NFC.
    if nfc && !raw.nfc().eq(normalized.chars()) {
        return Err(Error::Unicode);
    }
    Ok((normalized, spans))
}

fn marker_at(input: &[u8]) -> Option<(Id, usize)> {
    SPECIALS
        .iter()
        .enumerate()
        .find(|(_, marker)| input.starts_with(marker.as_bytes()))
        .map(|(n, marker)| (256 + n as Id, marker.len()))
}

fn pieces(tokenizer: &Tokenizer, raw: &[u8], route: bool) -> Result<Vec<Id>> {
    if !route {
        return tokenizer.encode(raw);
    }
    let mut ids = Vec::new();
    let mut start = 0;
    let mut cursor = 0;
    while cursor < raw.len() {
        if let Some((id, size)) = marker_at(&raw[cursor..]) {
            ids.extend(tokenizer.encode(&raw[start..cursor])?);
            ids.push(id);
            cursor += size;
            start = cursor;
        } else {
            cursor += 1;
        }
    }
    ids.extend(tokenizer.encode(&raw[start..])?);
    Ok(ids)
}

fn project(
    tok: &Tokenizer,
    norm: &[u8],
    ids: &[Id],
    spans: &[[usize; 4]],
) -> Result<Vec<TextToken>> {
    let mut start = 0;
    let mut left = 0;
    let mut tokens = Vec::with_capacity(ids.len());
    for &id in ids {
        let piece = if (256..260).contains(&id) {
            SPECIALS[(id - 256) as usize].as_bytes()
        } else {
            tok.vocab.piece(id)?
        };
        let end = start + piece.len();
        if norm.get(start..end) != Some(piece) {
            return Err(Error::Integrity);
        }
        while spans.get(left).is_some_and(|s| s[3] <= start) {
            left += 1;
        }
        let mut right = left;
        while spans.get(right).is_some_and(|s| s[3] < end) {
            right += 1;
        }
        let first = spans.get(left).ok_or(Error::Unicode)?;
        let last = spans.get(right).ok_or(Error::Unicode)?;
        tokens.push(TextToken {
            id,
            raw: [first[0], last[1]],
            norm: [start, end],
            graphemes: [left, right + 1],
            exact: start == first[2] && end == last[3],
        });
        start = end;
    }
    if start != norm.len() {
        return Err(Error::Integrity);
    }
    Ok(tokens)
}

impl Tokenizer {
    pub fn inspect_text(&self, bytes: &[u8], route: bool) -> Result<TextView> {
        let raw = std::str::from_utf8(bytes).map_err(|_| Error::Unicode)?;
        let (normalized, clusters) = normalize(raw, self.vocab.policy() == "nfc")?;
        let ids = pieces(self, normalized.as_bytes(), route)?;
        let tokens = project(self, normalized.as_bytes(), &ids, &clusters)?;
        Ok(TextView {
            normalized,
            clusters,
            tokens,
            ids,
        })
    }
}
