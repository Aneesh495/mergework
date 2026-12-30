//! Byte trie and shortest-path decoder. A start offset is visited only once.
use crate::{Id, Vocabulary, MAX_PIECE};
use std::collections::HashMap;

#[derive(Default)]
struct Node {
    children: HashMap<u8, usize>,
    token: Option<(Id, f64)>,
}

pub(crate) struct Encoder {
    nodes: Vec<Node>,
}

impl Encoder {
    pub fn new(vocab: &Vocabulary) -> Self {
        let mut nodes = vec![Node::default()];
        let total = vocab.weights.iter().sum::<u64>() as f64;
        for (id, word) in vocab.pieces.iter().enumerate() {
            if word.is_empty() {
                continue;
            }
            let mut cursor = 0;
            for &byte in word {
                match nodes[cursor].children.get(&byte) {
                    Some(&next) => cursor = next,
                    None => {
                        let index = nodes.len();
                        nodes.push(Node::default());
                        nodes[cursor].children.insert(byte, index);
                        cursor = index;
                    }
                }
            }
            nodes[cursor].token = Some((id as Id, (total / vocab.weights[id] as f64).ln()));
        }
        Self { nodes }
    }

    pub fn encode(&self, bytes: &[u8], mut trace: Option<&mut Vec<crate::Step>>) -> Vec<Id> {
        let mut scores = vec![f64::INFINITY; bytes.len() + 1];
        let mut previous = vec![None; bytes.len() + 1];
        scores[0] = 0.0;
        for start in 0..bytes.len() {
            let mut cursor = 0;
            for (index, byte) in bytes[start..].iter().take(MAX_PIECE).enumerate() {
                let Some(&next) = self.nodes[cursor].children.get(byte) else {
                    break;
                };
                cursor = next;
                if let Some((id, cost)) = self.nodes[cursor].token {
                    let end = start + index + 1;
                    let candidate = scores[start] + cost;
                    if candidate < scores[end] {
                        scores[end] = candidate;
                        previous[end] = Some((start, id));
                    }
                }
            }
        }
        let mut end = bytes.len();
        let mut output = Vec::new();
        while let Some((start, token)) = previous[end] {
            if let Some(steps) = trace.as_mut() {
                steps.push(crate::Step::Path {
                    token,
                    start,
                    end,
                    cost: scores[end],
                });
            }
            output.push(token);
            end = start;
        }
        output.reverse();
        output
    }
}
