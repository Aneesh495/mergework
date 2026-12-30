use mw_native::{Error, Tokenizer, MAX_INPUT};
use serde_json::json;
use sha2::{Digest, Sha256};

fn vocabulary() -> Tokenizer {
    let payload = json!({
        "algorithm": "bpe",
        "merges": [[97,98],[97,260],[260,98],[261,262],[97,97],[264,264]],
        "pieces": ["6162","616162","616262","616162616262","6161","61616161"],
        "policy":"identity",
        "specials":["<pad>","<bos>","<eos>","<mask>"],
        "unicode":"16.0.0",
        "weights":[]
    });
    let body = serde_json::to_vec(&payload).unwrap();
    let mut wire = b"MWAB\x01\x00".to_vec();
    wire.extend((body.len() as u32).to_le_bytes());
    wire.extend(body);
    wire.extend(Sha256::digest(&wire));
    Tokenizer::load(&wire).unwrap()
}

#[test]
fn exhaustive_chunking() {
    let tok = vocabulary();
    for bits in 0..=255 {
        let raw: Vec<u8> = (0..8).map(|i| b'a' + ((bits >> i) & 1)).collect();
        let expected = tok.encode(&raw).unwrap();
        for split in 0..=raw.len() {
            let mut stream = tok.stream().unwrap();
            let mut ids = stream.feed(&raw[..split]).unwrap();
            ids.extend(stream.feed(&[]).unwrap());
            ids.extend(stream.feed(&raw[split..]).unwrap());
            ids.extend(stream.finish());
            assert_eq!(ids, expected);
        }
    }
}

#[test]
fn failed_chunk_does_not_discard_pending() {
    let tok = vocabulary();
    let mut stream = tok.stream().unwrap();
    assert!(stream.feed(b"a").unwrap().is_empty());
    assert_eq!(stream.pending_ranks(), 1);
    assert_eq!(stream.feed(&vec![0; MAX_INPUT]), Err(Error::Budget));
    let mut ids = stream.feed(b"b").unwrap();
    ids.extend(stream.finish());
    assert_eq!(ids, [260]);
}
