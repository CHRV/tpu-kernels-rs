------------------------------ MODULE DmaSugar ------------------------------
EXTENDS Integers, Sequences, FiniteSets

\* The sugared DMA forms of `DmaSugar.lean` (`fetch`, `wait()` returning a
\* `Filled` witness, the tuple wait), in a loop unrolled for n = 0..MaxN
\* iterations (n chosen once), against an engine that completes transfers in
\* any order and at any time, with COUNTING semaphores: a DMA adds its size to
\* its semaphore when it lands; a wait blocks until the count reaches the size
\* of its own copy, then takes it off. A wait can therefore be satisfied by
\* another DMA on the same semaphore. A step that breaks a rule adds a name to
\* `viol`; the invariants read it. NOT the Rust code, and not the hardware: that
\* `tpu.wait_dma2` counts this way on a v5e is an assumption, the engine is the
\* abstract one of `DmaLifecycle.tla`.
CONSTANTS MaxN, Variant, Alias

Bufs == {0, 1}
Sems == {0, 1}
\* With Alias, both buffers use semaphore 0 (`DmaSemGrid::at([0])` taken twice),
\* and their copies have different sizes.
SemOf(b) == IF Alias THEN 0 ELSE b
Size(b) == IF Alias THEN b + 1 ELSE 1

S(b, k)  == [op |-> "start", buf |-> b, blk |-> k, len |-> 0]  \* copy_in of block k
W(b)     == [op |-> "wait",  buf |-> b, blk |-> 0, len |-> 0]  \* t.wait(), result dropped
WW(b)    == [op |-> "waitw", buf |-> b, blk |-> 0, len |-> 0]  \* let f = t.wait()
RW(b, k) == [op |-> "readw", buf |-> b, blk |-> k, len |-> 0]  \* f.load(), f for block k
IfArm(l) == [op |-> "if",    buf |-> 0, blk |-> 0, len |-> l]  \* a device `if`: the next l steps run, or not

\* let f = b.fetch(src)
Fetch(b, k) == <<S(b, k), WW(b)>>
\* let (fa, fc) = (a.copy_in(..), c.copy_in(..)).wait(): starts, then waits, in tuple order
Pair(a, c, k) == <<S(a, k), S(c, k), WW(a), WW(c)>>

\* Iteration i of the loop.
Body(i, n) ==
  CASE Variant = "fetch" -> Fetch(0, i) \o <<RW(0, i)>>
    [] Variant = "pair" -> Pair(0, 1, i) \o <<RW(0, i), RW(1, i)>>
    \* The copy of block i + 1 overlaps the work on block i (`Stream`, `chunk_stream`).
    [] Variant = "pipelined" ->
         (IF i + 1 < n THEN <<S((i + 1) % 2, i + 1)>> ELSE <<>>)
         \o <<WW(i % 2), RW(i % 2, i)>>
    \* What `Drop` at the end of a scope, or two nested closures, would give.
    [] Variant = "reversed" -> <<S(0, i), S(1, i), WW(1), WW(0), RW(0, i), RW(1, i)>>
    \* Two copies in flight, the first witness read before the second wait (the
    \* token API allows it; the tuple wait does not).
    [] Variant = "staggered" -> <<S(0, i), S(1, i), WW(0), RW(0, i), WW(1), RW(1, i)>>
    [] Variant = "dropped" -> Fetch(0, i) \o <<RW(0, i)>>
    \* The witness f of the first fill is kept while the buffer is fetched again.
    [] Variant = "stale" -> <<S(0, i), WW(0), S(0, i), W(0), RW(0, i)>>
    \* `fetch` in an arm, its witness read in the arm, or after it.
    [] Variant = "inside" -> <<IfArm(3)>> \o Fetch(0, i) \o <<RW(0, i)>>
    [] Variant = "outside" -> <<IfArm(2)>> \o Fetch(0, i) \o <<RW(0, i)>>
    [] Variant = "afterloop" -> Fetch(0, i)

RECURSIVE Unroll(_, _)
Unroll(i, n) == IF i >= n THEN <<>> ELSE Body(i, n) \o Unroll(i + 1, n)

Prologue(n) == IF Variant = "pipelined" /\ n > 0 THEN <<S(0, 0)>> ELSE <<>>

Epilogue(n) ==
  CASE Variant = "dropped" -> <<S(1, 0)>>          \* let _ = b.copy_in(..): never waited for
    [] Variant = "afterloop" -> <<RW(0, n - 1)>>   \* the last iteration's witness, after the loop
    [] OTHER -> <<>>

Prog(n) == Prologue(n) \o Unroll(0, n) \o Epilogue(n)

VARIABLES n, pc, flying, target, content, sem, dmas, pending, gen, wit, order, used, viol
vars == <<n, pc, flying, target, content, sem, dmas, pending, gen, wit, order, used, viol>>

Done == pc = Len(Prog(n)) + 1

Init ==
  /\ n \in 0..MaxN
  /\ pc = 1
  /\ flying = [b \in Bufs |-> FALSE]      \* the engine has not landed the copy yet
  /\ target = [b \in Bufs |-> -1]
  /\ content = [b \in Bufs |-> -1]        \* the block the buffer holds
  /\ sem = [p \in Sems |-> 0]             \* landed and not yet waited for
  /\ dmas = [p \in Sems |-> 0]            \* started and not yet waited for
  /\ pending = [b \in Bufs |-> FALSE]     \* a started copy the program has not waited for
  /\ gen = [b \in Bufs |-> 0]             \* waits on the buffer so far (its fill)
  /\ wit = [b \in Bufs |-> -1]            \* the fill of the live witness, -1 if none
  /\ order = <<>>                         \* buffers started and not waited, in start order
  /\ used = {}
  /\ viol = {}

Remove(s, b) == SelectSeq(s, LAMBDA x : x # b)

Start(i) ==
  /\ pc' = pc + 1
  /\ IF flying[i.buf] \/ pending[i.buf]
       THEN /\ viol' = viol \cup {"busy"}
            /\ UNCHANGED <<flying, target, pending, dmas, order>>
       ELSE /\ flying' = [flying EXCEPT ![i.buf] = TRUE]
            /\ target' = [target EXCEPT ![i.buf] = i.blk]
            /\ pending' = [pending EXCEPT ![i.buf] = TRUE]
            /\ dmas' = [dmas EXCEPT ![SemOf(i.buf)] = @ + 1]
            /\ order' = Append(order, i.buf)
            /\ UNCHANGED viol
  /\ UNCHANGED <<n, content, sem, gen, wit, used>>

WaitOp(i, newWitness) ==
  LET b == i.buf
      p == SemOf(i.buf)
  IN /\ sem[p] >= Size(b)                     \* blocks until enough has landed
     /\ sem' = [sem EXCEPT ![p] = @ - Size(b)]
     /\ dmas' = [dmas EXCEPT ![p] = @ - 1]
     /\ pending' = [pending EXCEPT ![b] = FALSE]
     /\ gen' = [gen EXCEPT ![b] = @ + 1]
     /\ wit' = IF newWitness THEN [wit EXCEPT ![b] = gen[b] + 1] ELSE wit
     /\ order' = Remove(order, b)
     /\ viol' = IF order # <<>> /\ Head(order) = b THEN viol ELSE viol \cup {"order"}
     /\ pc' = pc + 1
     /\ UNCHANGED <<n, flying, target, content, used>>

ReadW(i) ==
  LET b == i.buf IN
  /\ pc' = pc + 1
  /\ viol' = viol
       \cup (IF flying[b] THEN {"inflight"} ELSE {})
       \cup (IF wit[b] >= 0 /\ wit[b] # gen[b] THEN {"stale"} ELSE {})
       \cup (IF i.blk < 0 \/ content[b] # i.blk THEN {"block"} ELSE {})
  /\ used' = used \cup {i.blk}
  /\ UNCHANGED <<n, flying, target, content, sem, dmas, pending, gen, wit, order>>

If(i) ==
  /\ \/ pc' = pc + 1              \* the arm runs
     \/ pc' = pc + 1 + i.len      \* it does not
  /\ UNCHANGED <<n, flying, target, content, sem, dmas, pending, gen, wit, order, used, viol>>

Step ==
  /\ pc <= Len(Prog(n))
  /\ LET i == Prog(n)[pc] IN
     CASE i.op = "start" -> Start(i)
       [] i.op = "wait" -> WaitOp(i, FALSE)
       [] i.op = "waitw" -> WaitOp(i, TRUE)
       [] i.op = "readw" -> ReadW(i)
       [] i.op = "if" -> If(i)

\* The engine lands a copy at any time.
Complete ==
  \E b \in Bufs :
    /\ flying[b]
    /\ flying' = [flying EXCEPT ![b] = FALSE]
    /\ content' = [content EXCEPT ![b] = target[b]]
    /\ sem' = [sem EXCEPT ![SemOf(b)] = @ + Size(b)]
    /\ UNCHANGED <<n, pc, target, dmas, pending, gen, wit, order, used, viol>>

Finished == Done /\ UNCHANGED vars

Next == Step \/ Complete \/ Finished
Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ n \in 0..MaxN
  /\ pc \in 1..(Len(Prog(n)) + 1)
  /\ flying \in [Bufs -> BOOLEAN]
  /\ pending \in [Bufs -> BOOLEAN]
  /\ sem \in [Sems -> 0..3]
  /\ dmas \in [Sems -> 0..2]
  /\ viol \subseteq {"busy", "order", "inflight", "stale", "block"}

\* No read through a witness while the engine is still filling the buffer.
NoReadInFlight == "inflight" \notin viol
\* A witness reads only the fill it was made for (its generation is the current one).
NoStaleRead == "stale" \notin viol
\* A read sees the block the program believes it reads.
ReadsOwnBlock == "block" \notin viol
\* Waits come in the order of the starts (the tuple wait's contract).
WaitsInStartOrder == "order" \notin viol
\* No copy into a buffer that is still being filled or not yet waited for.
NoStartIntoBusy == "busy" \notin viol
\* One DMA at a time on a semaphore (the rule of `tpu-kernel`'s memory checker).
SemExclusive == \A p \in Sems : dmas[p] <= 1
\* When the program ends, every started DMA has been waited for and has landed.
NoDmaLeft == Done => \A b \in Bufs : ~pending[b] /\ ~flying[b]
\* ... and each block was read.
AllBlocksUsed == Done => used = 0..(n - 1)
=============================================================================
