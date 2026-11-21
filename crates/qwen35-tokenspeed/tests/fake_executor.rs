//! `TsServer` over a host executor: the passes of `qwen35::Executor` on a
//! model whose memory is a hash of the tokens read, in order, at the right
//! positions. A slot stepped while it should not, a prompt read out of
//! order or a chunk not aligned to 128 changes the tokens or fails.

#![allow(clippy::unwrap_used)]

use std::cell::Cell;
use std::rc::Rc;

use qwen35::{CHUNK, Completion, Executor, Request, Sampling, Server};
use qwen35_tokenspeed::{Error, TsServer};

const VOCAB: u32 = 61;
const EOS: u32 = 3;
const MAX_LEN: usize = 1024;

#[derive(Clone, Debug, PartialEq)]
struct Memory {
    hash: u64,
    len: usize,
}

impl Memory {
    fn empty() -> Self {
        Memory { hash: 7, len: 0 }
    }

    fn absorb(&mut self, token: u32, position: usize) {
        if position != self.len {
            // Read at the wrong place: garbage from now on.
            self.hash = 0xdead;
        }
        self.hash = self.hash.wrapping_mul(1_000_003).wrapping_add(u64::from(token) + 1);
        self.len = position + 1;
    }

    fn next(&self) -> u32 {
        (self.hash >> 7) as u32 % VOCAB
    }
}

/// Counts and failures shared with the test.
#[derive(Default)]
struct Probe {
    chunk_passes: Cell<usize>,
    steps: Cell<usize>,
    /// The step that fails, counted from 1.
    fail_step: Cell<usize>,
}

struct HostExecutor {
    slots: Vec<Memory>,
    probe: Rc<Probe>,
}

impl HostExecutor {
    fn new(slots: usize, probe: &Rc<Probe>) -> Self {
        HostExecutor { slots: vec![Memory::empty(); slots], probe: Rc::clone(probe) }
    }
}

impl Executor for HostExecutor {
    type Prefill = Memory;
    type Predicted = Vec<u32>;

    fn slots(&self) -> usize {
        self.slots.len()
    }
    fn max_len(&self) -> usize {
        MAX_LEN
    }
    fn vocab_size(&self) -> usize {
        VOCAB as usize
    }
    fn eos_token(&self) -> u32 {
        EOS
    }
    fn is_greedy_only(&self) -> bool {
        false
    }
    fn new_prefill(&mut self) -> qwen35::Result<Memory> {
        Ok(Memory::empty())
    }
    fn read(&mut self, prefill: &mut Memory, tokens: &[u32], start: usize) -> qwen35::Result<()> {
        // Chunks as `Server` and `Model::generate` read them.
        assert!(!tokens.is_empty() && tokens.len() <= CHUNK, "a chunk of {}", tokens.len());
        assert!(start.is_multiple_of(CHUNK), "a chunk at {start}");
        assert_eq!(start, prefill.len, "chunks out of order");
        for (i, &t) in tokens.iter().enumerate() {
            prefill.absorb(t, start + i);
        }
        self.probe.chunk_passes.set(self.probe.chunk_passes.get() + 1);
        Ok(())
    }
    fn first_token(&mut self, prefill: &Memory, _: &Sampling) -> qwen35::Result<u32> {
        Ok(prefill.next())
    }
    fn admit(&mut self, slot: usize, prefill: Memory) -> qwen35::Result<()> {
        self.slots[slot] = prefill;
        Ok(())
    }
    fn step(&mut self, tokens: &[u32], positions: &[usize]) -> qwen35::Result<Vec<u32>> {
        self.probe.steps.set(self.probe.steps.get() + 1);
        if self.probe.steps.get() == self.probe.fail_step.get() {
            return Err(qwen35::Error::Request("injected step failure".into()));
        }
        for (r, memory) in self.slots.iter_mut().enumerate() {
            memory.absorb(tokens[r], positions[r]);
        }
        Ok(self.slots.iter().map(Memory::next).collect())
    }
    fn choose(
        &mut self,
        predicted: &Vec<u32>,
        choices: &[Option<(Sampling, u64)>],
    ) -> qwen35::Result<Vec<u32>> {
        Ok(choices.iter().zip(predicted).map(|(c, &t)| if c.is_some() { t } else { 0 }).collect())
    }
    fn reset(&mut self) -> qwen35::Result<()> {
        self.slots.fill(Memory::empty());
        Ok(())
    }
}

/// The tokens `request` gets alone.
fn alone(request: &Request) -> Vec<u32> {
    let mut memory = Memory::empty();
    for (i, &t) in request.prompt.iter().enumerate() {
        memory.absorb(t, i);
    }
    let mut tokens = vec![memory.next()];
    loop {
        let &last = tokens.last().unwrap();
        if last == EOS || request.stop.contains(&last) || tokens.len() >= request.max_new {
            return tokens;
        }
        memory.absorb(last, request.prompt.len() + tokens.len() - 1);
        tokens.push(memory.next());
    }
}

fn workload(seed: u64, count: u64) -> Vec<Request> {
    let mut state = seed;
    let mut below = |n: u64| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) % n
    };
    (0..count)
        .map(|id| {
            let len = 1 + below(700) as usize;
            Request {
                id,
                prompt: (0..len).map(|_| 4 + below(57) as u32).collect(),
                max_new: (1 + below(150) as usize).min(MAX_LEN - len),
                sampling: Sampling::greedy(),
                stop: if id % 3 == 0 { vec![10, 11] } else { vec![] },
            }
        })
        .collect()
}

fn sorted(mut completions: Vec<Completion>) -> Vec<(u64, Vec<u32>)> {
    completions.sort_by_key(|c| c.id);
    completions.into_iter().map(|c| (c.id, c.tokens)).collect()
}

#[test]
fn each_request_gets_its_tokens_alone_and_the_server_s() {
    for slots in [1, 4, 16, 32] {
        for seed in [1, 2] {
            let requests = workload(seed, 50);
            let probe = Rc::new(Probe::default());
            let mut server = TsServer::with_executor(HostExecutor::new(slots, &probe)).unwrap();
            for request in &requests {
                server.submit(request.clone()).unwrap();
            }
            let got = sorted(server.run().unwrap());
            assert!(server.is_idle());
            let expected: Vec<(u64, Vec<u32>)> =
                requests.iter().map(|r| (r.id, alone(r))).collect();
            assert_eq!(got, expected, "{slots} slots, seed {seed}");

            // Server reads the prompts in the same aligned chunks.
            let server_probe = Rc::new(Probe::default());
            let mut plain = Server::with_executor(HostExecutor::new(slots, &server_probe));
            for request in &requests {
                plain.submit(request.clone()).unwrap();
            }
            assert_eq!(sorted(plain.run().unwrap()), expected);
            assert_eq!(probe.chunk_passes.get(), server_probe.chunk_passes.get());
            let whole: usize = requests.iter().map(|r| r.prompt.len().div_ceil(CHUNK)).sum();
            assert_eq!(probe.chunk_passes.get(), whole);
        }
    }
}

#[test]
fn requests_join_while_others_decode() {
    let requests = workload(3, 40);
    let probe = Rc::new(Probe::default());
    let mut server = TsServer::with_executor(HostExecutor::new(4, &probe)).unwrap();
    let mut pending = requests.iter().cloned();
    let mut completions = Vec::new();
    let mut rounds = 0;
    while !server.is_idle() || pending.len() > 0 {
        if rounds % 3 == 0
            && let Some(request) = pending.next()
        {
            server.submit(request).unwrap();
        }
        completions.extend(server.step().unwrap());
        let round = server.last_round();
        // A round reads prompts or steps, never both.
        assert!(!(round.stepped && round.chunk_passes > 0));
        rounds += 1;
    }
    let expected: Vec<(u64, Vec<u32>)> = requests.iter().map(|r| (r.id, alone(r))).collect();
    assert_eq!(sorted(completions), expected);
}

#[test]
fn a_failed_step_drops_the_batch_and_the_rest_goes_on() {
    let requests = workload(4, 12);
    let probe = Rc::new(Probe::default());
    probe.fail_step.set(5);
    let mut server = TsServer::with_executor(HostExecutor::new(4, &probe)).unwrap();
    for request in &requests {
        server.submit(request.clone()).unwrap();
    }
    let mut completions = Vec::new();
    let mut dropped = Vec::new();
    while !server.is_idle() {
        match server.step() {
            Ok(done) => completions.extend(done),
            Err(Error::Dropped { dropped: ids, .. }) => {
                dropped.extend(ids);
                completions.extend(server.take_completed());
            }
            Err(error) => panic!("{error}"),
        }
    }
    assert!(!dropped.is_empty());
    assert_eq!(completions.len() + dropped.len(), requests.len());
    for completion in completions {
        assert!(!dropped.contains(&completion.id));
        assert_eq!(completion.tokens, alone(&requests[completion.id as usize]));
    }
}

#[test]
fn requests_that_cannot_fit_are_refused_before_the_scheduler() {
    let probe = Rc::new(Probe::default());
    let mut server = TsServer::with_executor(HostExecutor::new(2, &probe)).unwrap();
    let request = |id, len, max_new| Request {
        id,
        prompt: vec![5; len],
        max_new,
        sampling: Sampling::greedy(),
        stop: vec![],
    };
    assert!(server.submit(request(0, 900, 300)).is_err());
    assert!(server.submit(request(1, 10, 0)).is_err());
    assert!(server.submit(request(2, 10, 5)).is_ok());
    assert!(server.submit(request(2, 10, 5)).is_err());
    assert_eq!(server.run().unwrap().len(), 1);
}
