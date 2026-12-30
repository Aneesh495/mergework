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

fn streamed(tokenizer: &Tokenizer, chunk: usize) -> Result<Vec<Id>, String> {
    if !(1..=65536).contains(&chunk) {
        return Err("invalid chunk size".into());
    }
    let mut stream = tokenizer.stream().map_err(|e| format!("{e:?}"))?;
    let mut input = io::stdin().lock();
    let mut buf = vec![0; chunk];
    let mut ids = Vec::new();
    loop {
        let count = input.read(&mut buf).map_err(|e| e.to_string())?;
        if count == 0 {
            break;
        }
        ids.extend(stream.feed(&buf[..count]).map_err(|e| format!("{e:?}"))?);
    }
    ids.extend(stream.finish());
    Ok(ids)
}

fn load(path: &std::ffi::OsStr) -> Result<Tokenizer, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let wire = bounded_read(file, 16 * 1024 * 1024)?;
    Tokenizer::load(&wire).map_err(|e| format!("{e:?}"))
}

fn read_ids() -> Result<Vec<Id>, String> {
    let raw = bounded_read(io::stdin(), MAX_INPUT * 6 + 2)?;
    serde_json::from_slice(&raw).map_err(|e| e.to_string())
}

fn main_result() -> Result<Vec<u8>, String> {
    let mut args = env::args_os().skip(1);
    let usage = "usage: mw-native <info|encode|decode|batch|stream|text|inspect|compat|compare|transduce> vocabulary.mw [option]";
    let cmd = args.next().ok_or(usage)?;
    let path = args.next().ok_or(usage)?;
    let extra = args.next();
    let flag = args.next();
    if args.next().is_some() || (flag.is_some() && cmd != "transduce") {
        return Err(usage.into());
    }
    let tokenizer = load(&path)?;
    if matches!(cmd.to_str(), Some("compat" | "compare" | "transduce")) {
        let target = load(&extra.ok_or(usage)?)?;
        if cmd == "compat" {
            let result = tokenizer.vocabulary().compatibility(target.vocabulary());
            return serde_json::to_vec(&result).map_err(|e| e.to_string());
        }
        let result = if cmd == "compare" {
            let raw = bounded_read(io::stdin(), MAX_INPUT)?;
            tokenizer.compare(&target, &raw)
        } else {
            let reencode = match flag {
                Some(value) if value == "--reencode" => true,
                None => false,
                _ => return Err(usage.into()),
            };
            tokenizer.transduce(&target, &read_ids()?, reencode)
        };
        return serde_json::to_vec(&result.map_err(|e| format!("{e:?}"))?)
            .map_err(|e| e.to_string());
    }
    if extra.is_some() && cmd != "stream" && cmd != "text" {
        return Err(usage.into());
    }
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
        Some("inspect") => {
            let bytes = bounded_read(io::stdin(), MAX_INPUT)?;
            let trace = tokenizer.inspect(&bytes).map_err(|e| format!("{e:?}"))?;
            serde_json::to_vec(&trace).map_err(|e| e.to_string())
        }
        Some("encode") => {
            let raw = bounded_read(io::stdin(), MAX_INPUT)?;
            let ids = tokenizer.encode(&raw).map_err(|e| format!("{e:?}"))?;
            serde_json::to_vec(&ids).map_err(|e| e.to_string())
        }
        Some("text") => {
            let route = match extra {
                None => false,
                Some(value) if value == "--specials" => true,
                Some(_) => return Err(usage.into()),
            };
            let bytes = bounded_read(io::stdin(), MAX_INPUT)?;
            let view = tokenizer
                .inspect_text(&bytes, route)
                .map_err(|e| format!("{e:?}"))?;
            serde_json::to_vec(&view).map_err(|e| e.to_string())
        }
        Some("batch") => {
            let raw = bounded_read(io::stdin(), 2 * 1024 * 1024)?;
            let records: Vec<String> = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
            let result = tokenizer
                .encode_hex_batch(&records)
                .map_err(|e| format!("{e:?}"))?;
            serde_json::to_vec(&result).map_err(|e| e.to_string())
        }
        Some("stream") => {
            let chunk = match extra {
                Some(value) => value
                    .to_str()
                    .ok_or(usage)?
                    .parse::<usize>()
                    .map_err(|_| usage)?,
                None => 4096,
            };
            serde_json::to_vec(&streamed(&tokenizer, chunk)?).map_err(|e| e.to_string())
        }
        Some("decode") => {
            let ids = read_ids()?;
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
