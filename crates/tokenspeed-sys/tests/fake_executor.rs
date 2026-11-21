//! The scheduler drives a fake executor shaped like qwen35's `Server`: a
//! prompt is read into a private state, copied into its slot once read, and
//! one batched step runs every slot. The fake's tokens are a function of what
//! each request has read, so every request's tokens are known in advance.

#![allow(clippy::unwrap_used)]

use std::collections::{HashMap, HashSet};

use tokenspeed_sys::{Config, Error, Event, Plan, Scheduler, Work};

/// A small deterministic generator (the tests need no `rand`).
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }
}

/// The token after `prompt` and `generated` (what the fake model predicts).
fn next_token(prompt: &[u32], generated: &[u32]) -> u32 {
    let mut hash = 17u64;
    for &t in prompt.iter().chain(generated) {
        hash = hash.wrapping_mul(31).wrapping_add(u64::from(t));
    }
    (hash % 1000) as u32
}

struct Request {
    prompt: Vec<u32>,
    max_new: usize,
}

#[derive(Default)]
struct Stats {
    rounds: usize,
    chunk_rows: usize,
    max_chunk_rows: usize,
}

/// Runs `requests` through a scheduler of `slots` slots, checking every
/// invariant the TPU executor relies on; returns each request's tokens.
fn serve(
    slots: usize,
    requests: &HashMap<String, Request>,
    stats: &mut Stats,
) -> HashMap<String, Vec<u32>> {
    let max_len = 1024;
    let mut scheduler =
        Scheduler::new(Config { slots, max_len, max_scheduled_tokens: 128 }).unwrap();
    for (id, request) in requests {
        scheduler.submit(id, &request.prompt, request.max_new).unwrap();
    }
    let mut read: HashMap<String, usize> = HashMap::new();
    let mut slot_of: HashMap<String, usize> = HashMap::new();
    let mut block_of: HashMap<String, i32> = HashMap::new();
    let mut tokens: HashMap<String, Vec<u32>> = HashMap::new();
    // In a slot (copied in), not finished.
    let mut live: HashSet<String> = HashSet::new();
    let mut done = 0;
    while done < requests.len() {
        stats.rounds += 1;
        assert!(stats.rounds < 100_000, "no progress");
        let Plan { rows, aborts } = scheduler.plan().unwrap();
        assert!(aborts.is_empty(), "{aborts:?}");
        let mut events = Vec::new();
        let mut decoded = HashSet::new();
        let mut occupied = HashSet::new();
        let mut completed = Vec::new();
        let mut chunk_rows = 0;
        for row in rows {
            let request = &requests[&row.id];
            assert_eq!(
                *slot_of.entry(row.id.clone()).or_insert(row.slot),
                row.slot,
                "{} moved",
                row.id
            );
            assert!(occupied.insert(row.slot), "two rows in slot {}", row.slot);
            assert!(row.kv_blocks <= 1, "{} holds {} KV blocks", row.id, row.kv_blocks);
            if let Some(block) = row.kv_block {
                assert_eq!(
                    *block_of.entry(row.id.clone()).or_insert(block),
                    block,
                    "{} KV block moved",
                    row.id
                );
            }
            match row.work {
                Work::Chunk { start, count, prompt_len, completes } => {
                    chunk_rows += 1;
                    assert_eq!(prompt_len, request.prompt.len());
                    assert_eq!(
                        start,
                        read.get(&row.id).copied().unwrap_or(0),
                        "{} chunk out of order",
                        row.id
                    );
                    assert!(count > 0 && start + count <= prompt_len);
                    assert!(!live.contains(&row.id));
                    read.insert(row.id.clone(), start + count);
                    assert_eq!(completes, start + count == prompt_len);
                    let token = completes.then(|| next_token(&request.prompt, &[]));
                    if let Some(token) = token {
                        tokens.insert(row.id.clone(), vec![token]);
                        completed.push(row.id.clone());
                    }
                    events.push(Event::Result { id: row.id, token });
                }
                Work::Decode => {
                    assert!(
                        live.contains(&row.id),
                        "{} decodes before its copy into the slot",
                        row.id
                    );
                    decoded.insert(row.id.clone());
                    let generated = tokens.get_mut(&row.id).unwrap();
                    let token = next_token(&request.prompt, generated);
                    generated.push(token);
                    events.push(Event::Result { id: row.id, token: Some(token) });
                }
            }
        }
        // The batched step runs every slot: a live request left out would
        // lose its memory.
        assert!(decoded.is_empty() || decoded == live, "a decode round left out a live request");
        stats.chunk_rows += chunk_rows;
        stats.max_chunk_rows = stats.max_chunk_rows.max(chunk_rows);
        // Copied into the slot after the step.
        live.extend(completed);
        for (id, generated) in &tokens {
            if live.contains(id) && generated.len() == requests[id].max_new {
                events.push(Event::Finish { id: id.clone() });
                live.remove(id);
                done += 1;
            }
        }
        scheduler.advance(&events).unwrap();
    }
    assert_eq!(scheduler.live(), 0);
    tokens
}

/// The tokens a request gets alone.
fn alone(request: &Request) -> Vec<u32> {
    let mut generated = Vec::new();
    while generated.len() < request.max_new {
        let token = next_token(&request.prompt, &generated);
        generated.push(token);
    }
    generated
}

fn workload(seed: u64, count: usize) -> HashMap<String, Request> {
    let mut rng = Lcg(seed);
    (0..count)
        .map(|i| {
            let prompt_len = 1 + rng.below(600) as usize;
            let max_new = (1 + rng.below(200) as usize).min(1024 - prompt_len);
            let prompt = (0..prompt_len).map(|_| rng.below(150_000) as u32).collect();
            (format!("r{i}"), Request { prompt, max_new })
        })
        .collect()
}

#[test]
fn every_request_gets_the_tokens_it_gets_alone() {
    for slots in [1, 4, 16, 32] {
        for seed in [1, 2, 3] {
            let requests = workload(seed, 60);
            let mut stats = Stats::default();
            let tokens = serve(slots, &requests, &mut stats);
            for (id, request) in &requests {
                assert_eq!(tokens[id], alone(request), "{id} with {slots} slots, seed {seed}");
            }
            assert!(stats.chunk_rows >= requests.len());
        }
    }
}

#[test]
fn several_prompts_share_a_round() {
    let mut stats = Stats::default();
    serve(16, &workload(7, 100), &mut stats);
    // Short prompts complete in the round of another's chunk.
    assert!(stats.max_chunk_rows > 1, "{}", stats.max_chunk_rows);
}

#[test]
fn caller_mistakes_never_reach_the_scheduler() {
    assert!(matches!(
        Scheduler::new(Config { slots: 0, max_len: 1024, max_scheduled_tokens: 128 }),
        Err(Error::Scheduler(_))
    ));
    let mut scheduler =
        Scheduler::new(Config { slots: 2, max_len: 1024, max_scheduled_tokens: 128 }).unwrap();
    assert!(matches!(scheduler.submit("a", &[1; 900], 300), Err(Error::Invalid(_))));
    assert!(matches!(scheduler.submit("a", &[], 3), Err(Error::Invalid(_))));
    assert!(matches!(scheduler.submit("a\0b", &[1], 3), Err(Error::Invalid(_))));
    scheduler.submit("a", &[1; 300], 3).unwrap();
    assert!(matches!(scheduler.submit("a", &[1; 3], 3), Err(Error::Invalid(_))));
    let event = Event::Result { id: "nobody".into(), token: None };
    assert!(matches!(scheduler.advance(&[event]), Err(Error::Invalid(_))));
}

#[test]
fn an_abort_mid_prompt_frees_the_slot() {
    let mut scheduler =
        Scheduler::new(Config { slots: 1, max_len: 1024, max_scheduled_tokens: 128 }).unwrap();
    scheduler.submit("long", &[5; 600], 4).unwrap();
    scheduler.submit("next", &[6; 10], 1).unwrap();
    let plan = scheduler.plan().unwrap();
    assert_eq!(plan.rows.len(), 1);
    assert_eq!(plan.rows[0].id, "long");
    let events =
        [Event::Result { id: "long".into(), token: None }, Event::Abort { id: "long".into() }];
    scheduler.advance(&events).unwrap();
    // The slot goes to the next request.
    let mut served = false;
    for _ in 0..10 {
        let plan = scheduler.plan().unwrap();
        let mut events = Vec::new();
        for row in plan.rows {
            assert_eq!(row.id, "next");
            assert_eq!(row.slot, 0);
            if let Work::Chunk { completes: true, .. } = row.work {
                events.push(Event::Result { id: row.id.clone(), token: Some(1) });
                events.push(Event::Finish { id: row.id });
                served = true;
            } else {
                events.push(Event::Result { id: row.id, token: None });
            }
        }
        scheduler.advance(&events).unwrap();
        if served {
            break;
        }
    }
    assert!(served);
    assert_eq!(scheduler.live(), 0);
}

#[test]
fn log_lines_carry_their_arguments() {
    assert_eq!(
        tokenspeed_sys::log_format_sample(),
        "int 42 str text {literal} double 2.5 enum 3 opaque ? missing {}"
    );
}

#[test]
fn the_sha256_matches_the_standard() {
    use sha2::Digest;
    let mut rng = Lcg(9);
    for len in [0usize, 1, 3, 55, 56, 63, 64, 65, 119, 120, 128, 1000, 4097] {
        let bytes: Vec<u8> = (0..len).map(|_| rng.below(256) as u8).collect();
        let expected: [u8; 32] = sha2::Sha256::digest(&bytes).into();
        assert_eq!(tokenspeed_sys::sha256(&bytes), expected, "{len} bytes");
    }
}
