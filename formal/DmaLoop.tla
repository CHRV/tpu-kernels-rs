------------------------------ MODULE DmaLoop ------------------------------
EXTENDS Integers, Sequences, FiniteSets

\* The double-buffered DMA pipeline of `DmaLoop.lean`, run against a DMA engine
\* that completes transfers in any order and at any time. The program is the
\* straight-line sequence of start / wait / use steps that a loop of `n` blocks
\* unrolls to (n is any of 0..MaxN, chosen once). A step that breaks a rule
\* sets `bad`; a wait with nothing to wait for has no enabled action, which is
\* a hang and shows up as a TLC deadlock. NOT the Rust code, and not the
\* hardware: the engine is the abstract one of `DmaLifecycle.tla`.
CONSTANTS MaxN, Variant

Bufs == {0, 1}
Idx(i) == i % 2

S(b, k) == [op |-> "start", buf |-> b, blk |-> k]
W(b) == [op |-> "wait", buf |-> b, blk |-> 0]
U(b, k) == [op |-> "use", buf |-> b, blk |-> k]

\* Iteration i of the peeled loop: prefetch i+1, wait for i, use i.
RECURSIVE Peeled(_, _)
Peeled(i, n) == IF i > n - 2 THEN <<>>
  ELSE <<S(Idx(i + 1), i + 1), W(Idx(i)), U(Idx(i), i)>> \o Peeled(i + 1, n)

\* The loop that prefetches under a condition on every iteration, i + 1 < n.
RECURSIVE Guarded(_, _)
Guarded(i, n) == IF i > n - 1 THEN <<>>
  ELSE (IF i + 1 < n THEN <<S(Idx(i + 1), i + 1)>> ELSE <<>>)
       \o <<W(Idx(i)), U(Idx(i), i)>> \o Guarded(i + 1, n)

\* A loop that prefetches on every iteration, the last one included.
RECURSIVE Always(_, _)
Always(i, n) == IF i > n - 1 THEN <<>>
  ELSE <<S(Idx(i + 1), i + 1), W(Idx(i)), U(Idx(i), i)>> \o Always(i + 1, n)

\* Using the buffer before waiting for its DMA.
RECURSIVE Late(_, _)
Late(i, n) == IF i > n - 2 THEN <<>>
  ELSE <<S(Idx(i + 1), i + 1), U(Idx(i), i), W(Idx(i))>> \o Late(i + 1, n)

Epilogue(n) == <<W(Idx(n - 1)), U(Idx(n - 1), n - 1)>>

Prog(n) ==
  CASE Variant = "peeled" ->
         IF n = 0 THEN <<>> ELSE <<S(0, 0)>> \o Peeled(0, n) \o Epilogue(n)
    [] Variant = "guarded" ->
         IF n = 0 THEN <<>> ELSE <<S(0, 0)>> \o Guarded(0, n)
    [] Variant = "always" ->
         IF n = 0 THEN <<>> ELSE <<S(0, 0)>> \o Always(0, n)
    [] Variant = "late" ->
         IF n = 0 THEN <<>> ELSE <<S(0, 0)>> \o Late(0, n) \o Epilogue(n)
    [] Variant = "doublewait" ->
         IF n = 0 THEN <<>> ELSE <<S(0, 0)>> \o Peeled(0, n) \o Epilogue(n) \o <<W(Idx(n - 1))>>
    [] Variant = "unguarded" ->
         <<S(0, 0)>> \o (IF n = 0 THEN <<>> ELSE Peeled(0, n) \o Epilogue(n))

VARIABLES n, pc, dma, target, content, used, bad
vars == <<n, pc, dma, target, content, used, bad>>

Done == pc = Len(Prog(n)) + 1

Init ==
  /\ n \in 0..MaxN
  /\ pc = 1
  /\ dma = [b \in Bufs |-> "idle"]
  /\ target = [b \in Bufs |-> -1]
  /\ content = [b \in Bufs |-> -1]
  /\ used = {}
  /\ bad = FALSE

Step ==
  /\ pc <= Len(Prog(n))
  /\ LET i == Prog(n)[pc] IN
     \/ /\ i.op = "start"
        /\ pc' = pc + 1
        /\ IF dma[i.buf] # "idle"
             THEN /\ bad' = TRUE \* a second DMA into a buffer already in one
                  /\ UNCHANGED <<dma, target>>
             ELSE /\ dma' = [dma EXCEPT ![i.buf] = "flying"]
                  /\ target' = [target EXCEPT ![i.buf] = i.blk]
                  /\ UNCHANGED bad
        /\ UNCHANGED <<n, content, used>>
     \/ /\ i.op = "wait"
        /\ dma[i.buf] = "landed" \* blocks until the DMA has completed
        /\ dma' = [dma EXCEPT ![i.buf] = "idle"]
        /\ pc' = pc + 1
        /\ UNCHANGED <<n, target, content, used, bad>>
     \/ /\ i.op = "use"
        /\ pc' = pc + 1
        /\ bad' = (bad \/ dma[i.buf] # "idle" \/ content[i.buf] # i.blk)
        /\ used' = used \cup {i.blk}
        /\ UNCHANGED <<n, dma, target, content>>

\* The engine finishes a transfer at any time.
Complete ==
  \E b \in Bufs :
    /\ dma[b] = "flying"
    /\ dma' = [dma EXCEPT ![b] = "landed"]
    /\ content' = [content EXCEPT ![b] = target[b]]
    /\ UNCHANGED <<n, pc, target, used, bad>>

Finished == Done /\ UNCHANGED vars

Next == Step \/ Complete \/ Finished
Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ n \in 0..MaxN
  /\ pc \in 1..(Len(Prog(n)) + 1)
  /\ dma \in [Bufs -> {"idle", "flying", "landed"}]
  /\ bad \in BOOLEAN

\* No step broke a rule: no second DMA into a busy buffer, no use of a buffer
\* before its wait or of the wrong block.
NoBad == ~bad
\* When the program ends, every started DMA has been waited for.
NoDmaLeft == Done => \A b \in Bufs : dma[b] = "idle"
\* ... and each block was used once.
AllBlocksUsed == Done => used = 0..(n - 1)
=============================================================================
