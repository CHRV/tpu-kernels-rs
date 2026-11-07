--------------------------- MODULE DmaLifecycle ---------------------------
EXTENDS Naturals, FiniteSets

\* Whole-buffer abstraction: identities denote disjoint physical regions.
\* This is a proposed checked protocol, NOT the current Rust implementation.
CONSTANTS EnforceLocks, AllowEarlyWait, AllowBusyReassign

Buffers == {"HBM", "VMEM0", "VMEM1", "SMEM"}
Transfers == {0, 1}
Tenants == {0, 1}
Phases == {"idle", "running", "completed"}

VARIABLES phase, source, target, active, owner, ticketOwner, initialized
vars == <<phase, source, target, active, owner, ticketOwner, initialized>>

Busy(t) == phase[t] # "idle"
Touches(t, b) == source[t] = b \/ target[t] = b
Free(b) == \A t \in Transfers : ~Busy(t) \/ ~Touches(t, b)
Compatible(s, d) ==
  \A t \in Transfers :
    ~Busy(t) \/ (target[t] # s /\ target[t] # d /\ source[t] # d)

Init ==
  /\ phase = [t \in Transfers |-> "idle"]
  /\ source = [t \in Transfers |-> "HBM"]
  /\ target = [t \in Transfers |-> "VMEM0"]
  /\ active = [t \in Transfers |-> FALSE]
  /\ owner = [b \in Buffers |-> 0]
  /\ ticketOwner = [t \in Transfers |-> 0]
  /\ initialized = [b \in Buffers |-> b = "HBM"]

\* Same-tenant permission is a policy assumption, not discovered ICI isolation.
Start(t, s, d) ==
  /\ phase[t] = "idle"
  /\ ~active[t]
  /\ s # d
  /\ initialized[s]
  /\ owner[s] = owner[d]
  /\ (~EnforceLocks \/ Compatible(s, d))
  /\ phase' = [phase EXCEPT ![t] = "running"]
  /\ source' = [source EXCEPT ![t] = s]
  /\ target' = [target EXCEPT ![t] = d]
  /\ active' = [active EXCEPT ![t] = TRUE]
  /\ ticketOwner' = [ticketOwner EXCEPT ![t] = owner[s]]
  /\ initialized' = [initialized EXCEPT ![d] = FALSE]
  /\ UNCHANGED owner

\* DMA completion is independent of calling wait; it is not fair by assumption.
Complete(t) ==
  /\ active[t]
  /\ active' = [active EXCEPT ![t] = FALSE]
  /\ phase' = [phase EXCEPT ![t] = "completed"]
  /\ initialized' = [initialized EXCEPT ![target[t]] = TRUE]
  /\ UNCHANGED <<source, target, owner, ticketOwner>>

Wait(t) ==
  /\ phase[t] = "completed" \/ (AllowEarlyWait /\ phase[t] = "running")
  /\ phase' = [phase EXCEPT ![t] = "idle"]
  /\ UNCHANGED <<source, target, active, owner, ticketOwner, initialized>>

\* Abstract write by the assigned tenant; unavailable during any DMA lease.
Write(b) ==
  /\ Free(b)
  /\ initialized' = [initialized EXCEPT ![b] = TRUE]
  /\ UNCHANGED <<phase, source, target, active, owner, ticketOwner>>

Reassign(b, tenant) ==
  /\ owner[b] # tenant
  /\ Free(b) \/ AllowBusyReassign
  /\ owner' = [owner EXCEPT ![b] = tenant]
  /\ initialized' = [initialized EXCEPT ![b] = FALSE]
  /\ UNCHANGED <<phase, source, target, active, ticketOwner>>

Next ==
  \/ \E t \in Transfers, s, d \in Buffers : Start(t, s, d)
  \/ \E t \in Transfers : Complete(t) \/ Wait(t)
  \/ \E b \in Buffers : Write(b)
  \/ \E b \in Buffers, tenant \in Tenants : Reassign(b, tenant)

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ phase \in [Transfers -> Phases]
  /\ source \in [Transfers -> Buffers]
  /\ target \in [Transfers -> Buffers]
  /\ active \in [Transfers -> BOOLEAN]
  /\ owner \in [Buffers -> Tenants]
  /\ ticketOwner \in [Transfers -> Tenants]
  /\ initialized \in [Buffers -> BOOLEAN]

NoConflictingDma ==
  \A i, j \in Transfers :
    (i # j /\ Busy(i) /\ Busy(j)) =>
      (target[i] # target[j] /\ target[i] # source[j] /\ source[i] # target[j])

LeaseHoldsUntilCompletion == \A t \in Transfers : active[t] => phase[t] = "running"
OwnersStable ==
  \A t \in Transfers : Busy(t) =>
    (owner[source[t]] = ticketOwner[t] /\ owner[target[t]] = ticketOwner[t])
SourceInitialized == \A t \in Transfers : Busy(t) => initialized[source[t]]
CompletedInitialized ==
  \A t \in Transfers : phase[t] = "completed" => initialized[target[t]]

=============================================================================
