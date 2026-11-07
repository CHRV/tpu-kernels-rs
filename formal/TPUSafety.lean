import TPUMemory

/-! Safe API obligations. Regions are mathematical: allocation/lowering/PJRT
remain trusted. Counterexamples disprove insufficient rules, not hardware. -/
namespace TPUSafety
open TPUMemory

inductive Mode where
  | read | write
  deriving DecidableEq

structure Lease where
  region : Region
  mode : Mode

def Compatible (a b : Lease) : Prop :=
  (a.mode = .read ∧ b.mode = .read) ∨ ¬ Overlap a.region b.region

def RaceFree (leases : List Lease) : Prop := leases.Pairwise Compatible

theorem acquire_preserves_race_freedom (leases : List Lease) (new : Lease)
    (safe : RaceFree leases) (guard : ∀ old ∈ leases, Compatible new old) :
    RaceFree (new :: leases) := by
  exact List.Pairwise.cons guard safe

-- Only completed leases may be released. The hardware event is an assumption
-- outside this list lemma: arbitrary filtering does not establish completion.
theorem release_preserves_race_freedom (leases : List Lease) (keep : Lease → Bool)
    (safe : RaceFree leases) : RaceFree (leases.filter keep) := by
  exact safe.filter keep

theorem shared_reads_compatible (a b : Region) :
    Compatible ⟨a, .read⟩ ⟨b, .read⟩ := by
  exact Or.inl ⟨rfl, rfl⟩

theorem overlapping_write_rejected (a b : Region) (overlap : Overlap a b) :
    ¬ Compatible ⟨a, .write⟩ ⟨b, .read⟩ := by
  simp [Compatible, overlap]

theorem parallel_tiles_disjoint (r : Region) (block i j : Nat) (ordered : i < j) :
    ¬ Overlap (slice r (i * block) block) (slice r (j * block) block) := by
  apply ordered_slices_disjoint
  have bound : i + 1 ≤ j := by omega
  simpa [Nat.add_mul] using Nat.mul_le_mul_right block bound

private def whole : Region := ⟨.hbm 0, 0, 16⟩

-- Different logical labels can still refer to the same physical interval.
theorem distinct_labels_not_disjoint :
    (0 : Nat) ≠ 1 ∧ Overlap whole whole := by
  exact ⟨by decide, rfl, 0, by simp [Contains, whole], by simp [Contains, whole]⟩

theorem wrapping_bounds_counterexample :
    (250 + 16) % 256 ≤ 256 ∧ ¬ (250 + 16 ≤ (256 : Nat)) := by
  decide

theorem partial_write_not_full_initialization :
    Contains whole 12 ∧ ¬ Contains (slice whole 0 8) 12 := by
  simp [Contains, slice, whole]

structure RemoteCompletion where
  sendDone : Bool
  receiveDone : Bool

def CanReuseSource (s : RemoteCompletion) : Prop := s.sendDone = true
def CanReadTarget (s : RemoteCompletion) : Prop := s.receiveDone = true

theorem send_completion_not_receive_completion :
    CanReuseSource ⟨true, false⟩ ∧ ¬ CanReadTarget ⟨true, false⟩ := by
  simp [CanReuseSource, CanReadTarget]

theorem receive_completion_not_send_completion :
    CanReadTarget ⟨false, true⟩ ∧ ¬ CanReuseSource ⟨false, true⟩ := by
  simp [CanReuseSource, CanReadTarget]

structure AsyncState where
  active : Bool
  leased : Bool

def AsyncSafe (s : AsyncState) : Prop := s.active = true → s.leased = true

def forgetGuard (s : AsyncState) : AsyncState := { s with leased := false }
def finishTransfer (s : AsyncState) : AsyncState := ⟨false, s.leased⟩

-- Releasing a guard is not completion. In particular, safe mem::forget can
-- bypass Drop: safety must not depend solely on a destructor being called.
theorem forgetting_guard_not_completion :
    AsyncSafe ⟨true, true⟩ ∧ ¬ AsyncSafe (forgetGuard ⟨true, true⟩) := by
  simp [AsyncSafe, forgetGuard]

theorem actual_completion_allows_release (s : AsyncState) :
    AsyncSafe (forgetGuard (finishTransfer s)) := by
  simp [AsyncSafe, forgetGuard, finishTransfer]

theorem flattened_peer_id_insufficient :
    0 * 2 + 2 < (2 * 2 : Nat) ∧ ¬ (2 < (2 : Nat)) := by
  decide

def StutteringStep (s next : Slot) : Prop := s = next ∨ Step s next

-- Memory safety is not a termination/fairness theorem.
theorem safe_trace_can_stall :
    ∃ trace : Nat → Slot,
      (∀ n, Invariant (trace n)) ∧
      (∀ n, StutteringStep (trace n) (trace (n + 1))) ∧
      (∀ n, (trace n).phase = .inFlight) := by
  refine ⟨fun _ => launch (initial 0), ?_, ?_, ?_⟩
  · intro n
    rfl
  · intro n
    exact Or.inl rfl
  · intro n
    rfl

#print axioms acquire_preserves_race_freedom
#print axioms release_preserves_race_freedom
#print axioms shared_reads_compatible
#print axioms overlapping_write_rejected
#print axioms parallel_tiles_disjoint
#print axioms distinct_labels_not_disjoint
#print axioms wrapping_bounds_counterexample
#print axioms partial_write_not_full_initialization
#print axioms send_completion_not_receive_completion
#print axioms receive_completion_not_send_completion
#print axioms forgetting_guard_not_completion
#print axioms actual_completion_allows_release
#print axioms flattened_peer_id_insufficient
#print axioms safe_trace_can_stall
end TPUSafety
