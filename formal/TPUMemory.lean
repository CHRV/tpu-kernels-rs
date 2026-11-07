import Std

/-!
Abstract obligations for a future checked TPU DSL. This is NOT a model of
libtpu, TPU firmware, or a proof that the Rust exporter refines these rules.
Addresses use mathematical naturals; the bounded-address theorem below makes
the additional machine-width precondition explicit.
-/
namespace TPUMemory

inductive Space where
  | host
  | hbm (chip : Nat)
  | vmem (chip core : Nat)
  | smem (chip core : Nat)
  deriving DecidableEq, Repr

structure Region where
  space : Space
  base : Nat
  size : Nat
  deriving Repr

def Contains (r : Region) (address : Nat) : Prop :=
  r.base ≤ address ∧ address < r.base + r.size

def Fits (r : Region) (offset count : Nat) : Prop :=
  offset + count ≤ r.size

def slice (r : Region) (offset count : Nat) : Region :=
  { r with base := r.base + offset, size := count }

theorem slice_contained (r : Region) (offset count address : Nat)
    (fits : Fits r offset count) (inside : Contains (slice r offset count) address) :
    Contains r address := by
  unfold Fits at fits
  unfold Contains slice at *
  simp only at inside
  omega

theorem slice_address_bounded (r : Region) (offset count address limit : Nat)
    (allocated : r.base + r.size ≤ limit) (fits : Fits r offset count)
    (inside : Contains (slice r offset count) address) : address < limit := by
  have h := slice_contained r offset count address fits inside
  unfold Contains at h
  omega

-- Equal numerical addresses in distinct memory spaces are not aliases.
def Overlap (a b : Region) : Prop :=
  a.space = b.space ∧ ∃ address, Contains a address ∧ Contains b address

theorem separate_spaces (a b : Region) (h : a.space ≠ b.space) : ¬ Overlap a b := by
  intro overlap
  exact h overlap.1

theorem ordered_slices_disjoint (r : Region) (a na b nb : Nat)
    (ordered : a + na ≤ b) : ¬ Overlap (slice r a na) (slice r b nb) := by
  rintro ⟨_, address, left, right⟩
  unfold Contains slice at left right
  simp only at left right
  omega

-- Obligations of a bounded tile loop and its two-slot prefetch schedule.
theorem tiled_loop_fits (steps block i : Nat) (inside : i < steps) :
    i * block + block ≤ steps * block := by
  have bound : i + 1 ≤ steps := by omega
  simpa [Nat.add_mul] using Nat.mul_le_mul_right block bound

theorem double_buffer_slots_distinct (i : Nat) : i % 2 ≠ 1 - i % 2 := by
  omega

-- A range check alone cannot justify an alignment annotation.
theorem bounds_do_not_imply_alignment :
    Fits ⟨.vmem 0 0, 0, 256⟩ 1 128 ∧ ¬ (128 ∣ (1 : Nat)) := by
  unfold Fits
  decide

inductive Phase where
  | available | inFlight | completed
  deriving DecidableEq, Repr

structure Ticket where
  tenant : Nat
  generation : Nat
  deriving DecidableEq, Repr

structure Slot where
  tenant : Nat
  generation : Nat
  phase : Phase
  initialized : Bool
  ticket : Option Ticket
  deriving DecidableEq, Repr

def initial (tenant : Nat) : Slot :=
  ⟨tenant, 0, .available, false, none⟩

def currentTicket (s : Slot) : Ticket := ⟨s.tenant, s.generation⟩

def launch (s : Slot) : Slot :=
  { s with phase := .inFlight, ticket := some (currentTicket s) }

def complete (s : Slot) : Slot :=
  { s with phase := .completed, initialized := true }

def waitDma (s : Slot) : Slot :=
  { s with phase := .available, ticket := none }

def reassign (s : Slot) (tenant : Nat) : Slot :=
  { s with tenant, generation := s.generation + 1, initialized := false }

def Invariant (s : Slot) : Prop :=
  match s.phase with
  | .available => s.ticket = none
  | .inFlight => s.ticket = some (currentTicket s)
  | .completed => s.ticket = some (currentTicket s) ∧ s.initialized = true

-- One exclusive destination lease. Completion is an abstract hardware event;
-- a wait cannot manufacture completion. This deliberately serializes accesses.
inductive Step : Slot → Slot → Prop where
  | launch (s) : s.phase = .available → Step s (launch s)
  | complete (s) : s.phase = .inFlight → Step s (complete s)
  | waitDma (s) : s.phase = .completed → Step s (waitDma s)
  | reassign (s tenant) : s.phase = .available → Step s (reassign s tenant)
  | write (s) : s.phase = .available →
      Step s { s with initialized := true }

theorem invariant_step {s next : Slot} (safe : Invariant s) (step : Step s next) :
    Invariant next := by
  cases step <;> simp_all [Invariant, launch, complete, waitDma, reassign, currentTicket]

inductive Reachable (tenant : Nat) : Slot → Prop where
  | init : Reachable tenant (initial tenant)
  | step : Reachable tenant s → Step s next → Reachable tenant next

theorem reachable_safe {tenant : Nat} {s : Slot} (r : Reachable tenant s) :
    Invariant s := by
  induction r with
  | init => rfl
  | step _ step ih => exact invariant_step ih step

def CanRead (s : Slot) : Prop := s.phase = .available ∧ s.initialized = true
def CanWrite (s : Slot) : Prop := s.phase = .available

theorem no_access_during_dma (s : Slot) (busy : s.phase = .inFlight) :
    ¬ CanRead s ∧ ¬ CanWrite s := by
  simp [CanRead, CanWrite, busy]

theorem no_read_after_reassign (s : Slot) (tenant : Nat) :
    ¬ CanRead (reassign s tenant) := by
  simp [CanRead, reassign]

theorem completion_has_current_owner {tenant : Nat} {s : Slot}
    (r : Reachable tenant s) (busy : s.phase = .inFlight) :
    s.ticket = some ⟨s.tenant, s.generation⟩ := by
  simpa [Invariant, busy, currentTicket] using reachable_safe r

-- Concrete negative witness: reassigning while DMA is in flight invalidates
-- the outstanding transfer's owner/generation, even with no pointer arithmetic.
theorem early_reassign_breaks_invariant :
    ¬ Invariant (reassign (launch (initial 0)) 1) := by
  simp [Invariant, reassign, launch, initial, currentTicket]

-- Explicit boundary between host DMA isolation and ICI authorization.
inductive Route where
  | hostDma | ici
  deriving DecidableEq, Repr

structure Access where
  tenant : Nat
  targetOwner : Nat
  route : Route
  deriving DecidableEq, Repr

def Permitted (iommu ici : Access → Prop) (a : Access) : Prop :=
  match a.route with
  | .hostDma => iommu a
  | .ici => ici a

-- These are assumptions on enforcement, not facts about Google's hardware.
theorem isolation_requires_both_paths (iommu ici : Access → Prop)
    (hostSound : ∀ a, a.route = .hostDma → iommu a → a.tenant = a.targetOwner)
    (iciSound : ∀ a, a.route = .ici → ici a → a.tenant = a.targetOwner)
    (a : Access) (allowed : Permitted iommu ici a) : a.tenant = a.targetOwner := by
  cases h : a.route with
  | hostDma => exact hostSound a h (by simpa [Permitted, h] using allowed)
  | ici => exact iciSound a h (by simpa [Permitted, h] using allowed)

theorem host_isolation_alone_insufficient :
    ∃ a : Access, Permitted (fun a => a.tenant = a.targetOwner) (fun _ => True) a ∧
      a.tenant ≠ a.targetOwner := by
  exact ⟨⟨0, 1, .ici⟩, True.intro, by decide⟩

#print axioms tiled_loop_fits
#print axioms double_buffer_slots_distinct
#print axioms slice_contained
#print axioms slice_address_bounded
#print axioms separate_spaces
#print axioms ordered_slices_disjoint
#print axioms reachable_safe
#print axioms completion_has_current_owner
#print axioms no_access_during_dma
#print axioms no_read_after_reassign
#print axioms bounds_do_not_imply_alignment
#print axioms early_reassign_breaks_invariant
#print axioms isolation_requires_both_paths
#print axioms host_isolation_alone_insufficient

end TPUMemory
