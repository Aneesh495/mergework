#![forbid(unsafe_code)]

use mw_native::{Id, Tokenizer, MAX_INPUT};
use serde_json::json;
use std::env;
use std::fs::File;
use std::io::{self, Read, Write};
use std::process::ExitCode;

fn bounded_read(reader: impl Read, limit: usize) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    reader
        .take((limit + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() > limit {
        return Err("input too large".into());
    }
    Ok(bytes)
}

fn main_result() -> Result<Vec<u8>, String> {
    let mut args = env::args_os().skip(1);
    let usage = "usage: mw-native <info|encode|decode> vocabulary.mw";
    let cmd = args.next().ok_or(usage)?;
    let path = args.next().ok_or(usage)?;
    if args.next().is_some() {
        return Err(usage.into());
    }
    let file = File::open(path).map_err(|e| e.to_string())?;
    let wire = bounded_read(file, 16 * 1024 * 1024)?;
    let tokenizer = Tokenizer::load(&wire).map_err(|e| format!("{e:?}"))?;
    match cmd.to_str() {
        Some("info") => {
            let vocab = tokenizer.vocabulary();
            let fingerprint: String = vocab
                .fingerprint()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            let info = json!({
                "algorithm": vocab.algorithm(),
                "policy": vocab.policy(),
                "size": vocab.size(),
                "vocab": fingerprint,
            });
            Ok(info.to_string().into_bytes())
        }
        Some("encode") => {
            let raw = bounded_read(io::stdin(), MAX_INPUT)?;
            let ids = tokenizer.encode(&raw).map_err(|e| format!("{e:?}"))?;
            serde_json::to_vec(&ids).map_err(|e| e.to_string())
        }
        Some("decode") => {
            let raw = bounded_read(io::stdin(), MAX_INPUT * 6 + 2)?;
            let ids: Vec<Id> = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
            tokenizer.decode(&ids).map_err(|e| format!("{e:?}"))
        }
        _ => Err(usage.into()),
    }
}

fn main() -> ExitCode {
    let result =
        main_result().and_then(|data| io::stdout().write_all(&data).map_err(|e| e.to_string()));
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{}", json!({"error": message}));
            ExitCode::from(2)
        }
    }
}
