//! Greedy byte BPE using a linked array and stale-entry checks.
use crate::{Id, Vocabulary, BASE};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

type Queue = BinaryHeap<Reverse<(Id, usize, usize)>>;

pub(crate) struct Encoder {
    ranks: HashMap<(Id, Id), Id>,
}

struct Node {
    id: Id,
    prev: Option<usize>,
    next: Option<usize>,
    alive: bool,
}

impl Encoder {
    pub fn new(vocab: &Vocabulary) -> Self {
        let ranks = vocab
            .merges
            .iter()
            .enumerate()
            .map(|(i, &pair)| (pair, (i + BASE) as Id))
            .collect();
        Self { ranks }
    }

    fn enqueue(&self, nodes: &[Node], i: usize, queue: &mut Queue) {
        if let Some(j) = nodes[i].next {
            let pair = (nodes[i].id, nodes[j].id);
            if let Some(&rank) = self.ranks.get(&pair) {
                queue.push(Reverse((rank, i, j)));
            }
        }
    }

    pub fn encode(&self, bytes: &[u8], mut trace: Option<&mut Vec<crate::Step>>) -> Vec<Id> {
        let mut nodes: Vec<Node> = bytes
            .iter()
            .enumerate()
            .map(|(index, &byte)| Node {
                id: Id::from(byte),
                prev: index.checked_sub(1),
                next: (index + 1 < bytes.len()).then_some(index + 1),
                alive: true,
            })
            .collect();
        let mut queue = Queue::new();
        for i in 0..nodes.len() {
            self.enqueue(&nodes, i, &mut queue);
        }
        while let Some(Reverse((rank, left, right))) = queue.pop() {
            if !nodes[left].alive || nodes[left].next != Some(right) {
                continue;
            }
            if self.ranks.get(&(nodes[left].id, nodes[right].id)) != Some(&rank) {
                continue;
            }
            if let Some(steps) = trace.as_mut() {
                steps.push(crate::Step::Merge {
                    rank,
                    start: left,
                    end: nodes[right].next.unwrap_or(bytes.len()),
                    parents: [nodes[left].id, nodes[right].id],
                });
            }
            nodes[left].id = rank;
            nodes[left].next = nodes[right].next;
            nodes[right].alive = false;
            if let Some(next) = nodes[left].next {
                nodes[next].prev = Some(left);
            }
            if let Some(prev) = nodes[left].prev {
                self.enqueue(&nodes, prev, &mut queue);
            }
            self.enqueue(&nodes, left, &mut queue);
        }
        nodes.iter().filter(|n| n.alive).map(|n| n.id).collect()
    }
}
