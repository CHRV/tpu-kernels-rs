//! The bookkeeping of greedy speculative decoding, apart from the device:
//! which tokens each chunked pass reads, and which of its predictions become
//! tokens.

use crate::error::{Error, Result};
use crate::model::CHUNK;

/// What speculative decoding asks of the model.
pub(crate) trait Verifier {
    /// Reads `block` at positions `start..` in one chunked pass, keeping the
    /// recurrent states it replaces, and returns the greedy predictions
    /// after [`crate::kernels::ROWS`] rows of it starting at `row` (the rows
    /// the head reads at once).
    fn read(&mut self, block: &[u32], start: usize, row: usize) -> Result<Vec<u32>>;
    /// Undoes the last [`Self::read`]: puts back the recurrent states.
    fn undo(&mut self);
    /// The multi-token head's guess after the last of `next`: row `r` of the
    /// last pass, at position `start + r`, is paired with `next[r]`.
    fn draft(&mut self, next: &[u32], start: usize) -> Result<u32>;
}

/// What a run of speculative decoding produced.
pub(crate) struct Speculated {
    /// The new tokens, `first` included, at most `max_new`.
    pub(crate) tokens: Vec<u32>,
    /// Guesses checked.
    pub(crate) drafted: usize,
    /// Guesses the model agreed with.
    pub(crate) accepted: usize,
}

/// Greedy speculative decoding after a prompt of `limits.prompt_len` tokens,
/// read, whose prediction is `first` and the head's guess after it `draft`.
///
/// The model has read the tokens before position `committed`; `pending` are
/// produced tokens it has yet to read, the last of them followed by the guess
/// `draft`. One chunked pass reads `pending + [draft]`: if its prediction
/// after `pending` is `draft`, both `draft` and the prediction after it are
/// new tokens and the pass is kept; otherwise its prediction replaces
/// `draft`, the pass is undone, and `pending` grows by that token. When
/// `pending` and a guess no longer fit in a chunk or in the context, the pass
/// reads `pending` alone and is kept, as plain decoding would. The tokens are
/// those of plain greedy decoding, however many guesses are wrong.
pub(crate) fn speculate(
    verifier: &mut impl Verifier,
    limits: Limits,
    first: u32,
    mut draft: u32,
) -> Result<Speculated> {
    let Limits { prompt_len, max_new, max_len, eos } = limits;
    let mut tokens = vec![first];
    let (mut committed, mut pending) = (prompt_len, vec![first]);
    let (mut drafted, mut accepted) = (0, 0);
    while tokens.len() < max_new && !tokens.contains(&eos) {
        let r = pending.len();
        if committed + r > max_len {
            break;
        }
        let guessed = r < CHUNK && committed + r < max_len;
        let mut block = pending.clone();
        if guessed {
            block.push(draft);
        }
        // The head reads its rows from the last of `pending` on: the
        // prediction after it, then the one after the guess.
        let predicted = verifier.read(&block, committed, r - 1)?;
        let after = |i: usize| {
            predicted
                .get(i)
                .copied()
                .ok_or_else(|| Error::Request("the head returned too few rows".into()))
        };
        let start = committed;
        let mut next = block[1..].to_vec();
        let predicted = after(0)?;
        if guessed && predicted == draft {
            drafted += 1;
            accepted += 1;
            let bonus = after(1)?;
            tokens.extend([draft, bonus]);
            next.push(bonus);
            committed += r + 1;
            pending = vec![bonus];
        } else {
            tokens.push(predicted);
            next.truncate(r - 1);
            next.push(predicted);
            if guessed {
                drafted += 1;
                verifier.undo();
                pending.push(predicted);
            } else {
                committed += r;
                pending = vec![predicted];
            }
        }
        draft = verifier.draft(&next, start)?;
    }
    if let Some(end) = tokens.iter().position(|&t| t == eos) {
        tokens.truncate(end + 1);
    }
    tokens.truncate(max_new);
    Ok(Speculated { tokens, drafted, accepted })
}

/// Where speculative decoding stops.
#[derive(Clone, Copy)]
pub(crate) struct Limits {
    /// Tokens of the prompt, read before decoding starts.
    pub(crate) prompt_len: usize,
    /// Most new tokens.
    pub(crate) max_new: usize,
    /// Positions of the caches.
    pub(crate) max_len: usize,
    /// The end-of-text token.
    pub(crate) eos: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::ROWS;

    /// Whether the head's guess number `n` is right.
    type Guesses = fn(usize) -> bool;

    /// A deterministic "model": the greedy token after `sequence`.
    fn greedy(sequence: &[u32]) -> u32 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &t in sequence {
            h = (h ^ u64::from(t)).wrapping_mul(0x100_0000_01b3);
        }
        (h % 1000) as u32
    }

    /// A model whose head guesses right only where `right(n)` says so, `n`
    /// numbering the guesses; it reads like the device: the head sees
    /// [`ROWS`] rows at once, wrapping past the end of the chunk.
    struct Fake {
        /// Tokens read and kept, prompt included.
        read: Vec<u32>,
        /// The last pass, not yet kept or undone.
        last: Option<(usize, Vec<u32>)>,
        /// The first token of the last pass.
        block_first: u32,
        guesses: usize,
        /// Positions of the caches.
        max_len: usize,
        right: Guesses,
    }

    impl Fake {
        fn keep(&mut self) {
            if let Some((start, block)) = self.last.take() {
                assert_eq!(start, self.read.len(), "a pass read at the wrong position");
                self.read.extend(block);
            }
        }
    }

    impl Verifier for Fake {
        fn read(&mut self, block: &[u32], start: usize, row: usize) -> Result<Vec<u32>> {
            self.keep();
            assert!(block.len() <= CHUNK && start + block.len() <= self.max_len);
            let mut chunk = vec![0; CHUNK];
            let mut context = self.read.clone();
            for (r, &t) in block.iter().enumerate() {
                context.push(t);
                chunk[r] = greedy(&context);
            }
            self.last = Some((start, block.to_vec()));
            self.block_first = block[0];
            Ok((0..ROWS as usize).map(|i| chunk[(row + i) % CHUNK]).collect())
        }

        fn undo(&mut self) {
            self.last = None;
        }

        fn draft(&mut self, next: &[u32], start: usize) -> Result<u32> {
            // Rows `start..` of the last pass hold its block's first token,
            // then `next` but its last; `next[r]` follows row `r`.
            assert_eq!(start, self.read.len(), "a guess from the wrong position");
            let mut sequence = self.read.clone();
            sequence.push(self.block_first);
            sequence.extend(next);
            let n = self.guesses;
            self.guesses += 1;
            let correct = greedy(&sequence);
            Ok(if (self.right)(n) { correct } else { correct + 1000 })
        }
    }

    /// Plain greedy decoding of `max_new` tokens, up to `max_len` positions.
    fn plain(prompt: &[u32], max_new: usize, max_len: usize) -> Vec<u32> {
        let mut sequence = prompt.to_vec();
        let mut tokens = vec![greedy(&sequence)];
        let mut position = prompt.len();
        while tokens.len() < max_new && position < max_len {
            sequence.push(tokens[tokens.len() - 1]);
            position += 1;
            tokens.push(greedy(&sequence));
        }
        tokens
    }

    fn run(right: Guesses, max_new: usize, max_len: usize) -> (Vec<u32>, Speculated) {
        let prompt: Vec<u32> = vec![3, 1, 4, 1, 5];
        let first = greedy(&prompt);
        let mut fake =
            Fake { read: prompt.clone(), last: None, block_first: 0, guesses: 1, max_len, right };
        let mut after = prompt.clone();
        after.push(first);
        let draft = if right(0) { greedy(&after) } else { greedy(&after) + 1000 };
        let limits = Limits { prompt_len: prompt.len(), max_new, max_len, eos: u32::MAX };
        let speculated = speculate(&mut fake, limits, first, draft).unwrap();
        (plain(&prompt, max_new, max_len), speculated)
    }

    /// Guesses right: always, never, one in three, or after runs of 15, 16,
    /// 40 and 200 wrong ones.
    const GUESSES: [(&str, Guesses); 7] = [
        ("always right", |_| true),
        ("always wrong", |_| false),
        ("one in three right", |n| n % 3 == 0),
        ("15 wrong, then right", |n| n % 16 == 15),
        ("16 wrong, then right", |n| n % 17 == 16),
        ("40 wrong, then right", |n| n % 41 == 40),
        ("200 wrong, then right", |n| n % 201 == 200),
    ];

    #[test]
    fn long_runs_of_wrong_guesses_give_the_greedy_tokens() {
        for (name, right) in GUESSES {
            for max_new in [1, 2, 50, 400] {
                let (expected, speculated) = run(right, max_new, 1024);
                assert_eq!(speculated.tokens, expected, "{name}, {max_new} tokens");
                assert!(speculated.accepted <= speculated.drafted, "{name}");
            }
        }
    }

    #[test]
    fn decodes_up_to_the_end_of_the_context_like_plain_decoding() {
        for (name, right) in GUESSES {
            for max_len in [6, 7, 8, 100, 200] {
                let (expected, speculated) = run(right, 1000, max_len);
                assert_eq!(speculated.tokens, expected, "{name}, context of {max_len}");
            }
        }
    }
}
