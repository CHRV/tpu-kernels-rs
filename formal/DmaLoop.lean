/-! Loop-carried DMA tokens.

A proposed rule for the kernel API: a started DMA is a value (`dma`) that owns
its VMEM buffer until `wait` returns the buffer, and such values may be carried
through `fori_loop` / `while_loop` / `when` like tiles and scalars.  The type of
every carried variable must be the same at the end of a body as at its start,
and both arms of a conditional must end with the same types.

This file checks that the rule is sound for a small imperative language:
a well-typed program never waits for a DMA it has not started, never uses a
buffer that a DMA owns, never gives one physical buffer to two names, and, if
its final type holds no `dma`, leaves no DMA unwaited.  Loop counts and
conditions are arbitrary (the semantics is relational, so a theorem covers every
choice, including zero iterations).

NOT checked: the Rust implementation (this is a model of the rule, not a proof
of the code), the hardware completing DMAs (liveness is the TLA+ model's job,
`DmaLoop.tla`), and addresses inside a buffer (`TPUMemory.lean`).  Rust is
affine, not linear: dropping a `dma` is possible, and is caught at run time by
the in-flight counter of `KernelBuilder`, which this model does not represent.
-/
set_option linter.unusedSimpArgs false

namespace DmaLoop

abbrev Var := Nat

inductive Kind where
  | empty | buf | dma
  deriving DecidableEq

/-- What a variable holds at run time. `p` is the physical buffer. -/
inductive Val where
  | empty
  | buf (p : Nat)
  | dma (p : Nat)
  deriving DecidableEq

def Val.kind : Val → Kind
  | .empty => .empty
  | .buf _ => .buf
  | .dma _ => .dma

def Val.phys : Val → Option Nat
  | .empty => Option.none
  | .buf p => some p
  | .dma p => some p

abbrev Store := Var → Val
abbrev Ctx := Var → Kind

def upd {α : Type} (f : Var → α) (x : Var) (v : α) : Var → α :=
  fun y => if y = x then v else f y

@[simp] theorem upd_same {α : Type} (f : Var → α) (x : Var) (v : α) : upd f x v x = v := by
  simp [upd]

theorem upd_other {α : Type} (f : Var → α) (x y : Var) (v : α) (h : y ≠ x) :
    upd f x v y = f y := by
  simp [upd, h]

inductive Stmt where
  /-- `start d b`: `d` takes the buffer in `b`, which is no longer usable. -/
  | start (d b : Var)
  /-- `wait d b`: `b` gets back the buffer of the DMA in `d`. -/
  | wait (d b : Var)
  /-- Reads or writes the buffer in `b`. -/
  | use (b : Var)
  /-- Gives up the buffer in `b` (dropping a buffer is harmless). -/
  | release (b : Var)
  /-- `move dst src`: a loop-carried variable is renamed. -/
  | move (dst src : Var)
  | seq (s t : Stmt)
  /-- Runs the body any number of times, zero included. -/
  | loop (s : Stmt)
  /-- Runs either arm. -/
  | ite (s t : Stmt)
  | skip

open Stmt

/-- Big-step semantics. A derivation is one execution; the choices of loop
counts and branches are the choices of constructors. -/
inductive Exec : Stmt → Store → Store → Prop where
  | start {σ : Store} {d b p : Nat} :
      σ b = .buf p → Exec (start d b) σ (upd (upd σ b .empty) d (.dma p))
  | wait {σ : Store} {d b p : Nat} :
      σ d = .dma p → Exec (wait d b) σ (upd (upd σ d .empty) b (.buf p))
  | use {σ : Store} {b p : Nat} : σ b = .buf p → Exec (use b) σ σ
  | release {σ : Store} {b p : Nat} : σ b = .buf p → Exec (release b) σ (upd σ b .empty)
  | move {σ : Store} {dst src : Nat} :
      Exec (move dst src) σ (upd (upd σ src .empty) dst (σ src))
  | seq {s t : Stmt} {σ τ ρ : Store} : Exec s σ τ → Exec t τ ρ → Exec (seq s t) σ ρ
  | loop0 {s : Stmt} {σ : Store} : Exec (loop s) σ σ
  | loopS {s : Stmt} {σ τ ρ : Store} : Exec s σ τ → Exec (loop s) τ ρ → Exec (loop s) σ ρ
  | iteL {s t : Stmt} {σ τ : Store} : Exec s σ τ → Exec (ite s t) σ τ
  | iteR {s t : Stmt} {σ τ : Store} : Exec t σ τ → Exec (ite s t) σ τ
  | skip {σ : Store} : Exec skip σ σ

/-- Some execution gets stuck: a `wait` with nothing to wait for (on hardware
a hang), or a use of a buffer that a DMA owns or that does not exist. -/
inductive Fail : Stmt → Store → Prop where
  | start {σ : Store} {d b : Nat} : (∀ p, σ b ≠ .buf p) → Fail (start d b) σ
  | wait {σ : Store} {d b : Nat} : (∀ p, σ d ≠ .dma p) → Fail (wait d b) σ
  | use {σ : Store} {b : Nat} : (∀ p, σ b ≠ .buf p) → Fail (use b) σ
  | release {σ : Store} {b : Nat} : (∀ p, σ b ≠ .buf p) → Fail (release b) σ
  | seq1 {s t : Stmt} {σ : Store} : Fail s σ → Fail (seq s t) σ
  | seq2 {s t : Stmt} {σ τ : Store} : Exec s σ τ → Fail t τ → Fail (seq s t) σ
  | loop1 {s : Stmt} {σ : Store} : Fail s σ → Fail (loop s) σ
  | loop2 {s : Stmt} {σ τ : Store} : Exec s σ τ → Fail (loop s) τ → Fail (loop s) σ
  | iteL {s t : Stmt} {σ : Store} : Fail s σ → Fail (ite s t) σ
  | iteR {s t : Stmt} {σ : Store} : Fail t σ → Fail (ite s t) σ

/-- The static rule: what the builder checks. -/
inductive Check : Stmt → Ctx → Ctx → Prop where
  | start {Γ : Ctx} {d b : Nat} :
      Γ b = .buf → Check (start d b) Γ (upd (upd Γ b .empty) d .dma)
  | wait {Γ : Ctx} {d b : Nat} :
      Γ d = .dma → Check (wait d b) Γ (upd (upd Γ d .empty) b .buf)
  | use {Γ : Ctx} {b : Nat} : Γ b = .buf → Check (use b) Γ Γ
  | release {Γ : Ctx} {b : Nat} : Γ b = .buf → Check (release b) Γ (upd Γ b .empty)
  | move {Γ : Ctx} {dst src : Nat} :
      Check (move dst src) Γ (upd (upd Γ src .empty) dst (Γ src))
  | seq {s t : Stmt} {Γ Δ Θ : Ctx} : Check s Γ Δ → Check t Δ Θ → Check (seq s t) Γ Θ
  /-- The body must end with the types it started with. -/
  | loop {s : Stmt} {Γ : Ctx} : Check s Γ Γ → Check (loop s) Γ Γ
  /-- Both arms must end with the same types. -/
  | ite {s t : Stmt} {Γ Δ : Ctx} : Check s Γ Δ → Check t Γ Δ → Check (ite s t) Γ Δ
  | skip {Γ : Ctx} : Check skip Γ Γ

/-- The store has the kinds the context says. -/
def Agree (Γ : Ctx) (σ : Store) : Prop := ∀ x, (σ x).kind = Γ x

/-- No physical buffer is held by two variables. -/
def Inj (σ : Store) : Prop :=
  ∀ x y p, (σ x).phys = some p → (σ y).phys = some p → x = y

theorem agree_upd {Γ : Ctx} {σ : Store} (h : Agree Γ σ) (x : Var) (v : Val) :
    Agree (upd Γ x v.kind) (upd σ x v) := by
  intro y
  by_cases hy : y = x
  · subst hy; simp
  · simp [upd, hy, h y]

/-- Writing `v` into `x` keeps injectivity if no other variable holds the
physical buffer of `v`. -/
theorem inj_upd {σ : Store} (h : Inj σ) (x : Var) (v : Val)
    (fresh : ∀ p, v.phys = some p → ∀ y, y ≠ x → (σ y).phys ≠ some p) :
    Inj (upd σ x v) := by
  intro a b q ha hb
  by_cases hax : a = x
  · subst hax
    rw [upd_same] at ha
    by_cases hbx : b = a
    · exact hbx.symm
    · rw [upd_other _ _ _ _ hbx] at hb
      exact absurd hb (fresh q ha b hbx)
  · rw [upd_other _ _ _ _ hax] at ha
    by_cases hbx : b = x
    · subst hbx
      rw [upd_same] at hb
      exact absurd ha (fresh q hb a hax)
    · rw [upd_other _ _ _ _ hbx] at hb
      exact h a b q ha hb

theorem inj_clear {σ : Store} (h : Inj σ) (x : Var) : Inj (upd σ x .empty) :=
  inj_upd h x .empty (by intro p hp; simp [Val.phys] at hp)

/-- Replacing the buffer in `src` by a value `v` of the same physical buffer in
`dst` (clearing `src` first, so that `dst = src` is allowed) keeps
injectivity. -/
theorem inj_transfer {σ : Store} (h : Inj σ) (src dst : Var) (v : Val)
    (hv : v.phys = (σ src).phys) : Inj (upd (upd σ src .empty) dst v) := by
  apply inj_upd (inj_clear h src)
  intro p hp y hy
  by_cases hys : y = src
  · subst hys; simp [Val.phys]
  · rw [upd_other _ _ _ _ hys]
    intro hyp
    rw [hv] at hp
    exact hys (h y src p hyp hp)

theorem kind_buf {v : Val} (h : v.kind = .buf) : ∃ p, v = .buf p := by
  cases v <;> simp [Val.kind] at h <;> exact ⟨_, rfl⟩

theorem kind_dma {v : Val} (h : v.kind = .dma) : ∃ p, v = .dma p := by
  cases v <;> simp [Val.kind] at h <;> exact ⟨_, rfl⟩

/-- **Preservation**: an execution of a well-typed statement from a store that
agrees with its context ends in a store that agrees with the final context, and
still holds each physical buffer in at most one variable. -/
theorem preservation {s : Stmt} {σ σ' : Store} (h : Exec s σ σ') :
    ∀ {Γ Δ : Ctx}, Check s Γ Δ → Agree Γ σ → Inj σ → Agree Δ σ' ∧ Inj σ' := by
  induction h with
  | start hb =>
    intro Γ Δ hc ha hi
    cases hc
    refine ⟨agree_upd (agree_upd ha _ .empty) _ (.dma _), ?_⟩
    exact inj_transfer hi _ _ _ (by simp [hb, Val.phys])
  | wait hd =>
    intro Γ Δ hc ha hi
    cases hc
    refine ⟨agree_upd (agree_upd ha _ .empty) _ (.buf _), ?_⟩
    exact inj_transfer hi _ _ _ (by simp [hd, Val.phys])
  | use hb =>
    intro Γ Δ hc ha hi
    cases hc
    exact ⟨ha, hi⟩
  | release hb =>
    intro Γ Δ hc ha hi
    cases hc
    exact ⟨agree_upd ha _ .empty, inj_clear hi _⟩
  | move =>
    intro Γ Δ hc ha hi
    cases hc
    rename_i σ0 dst src
    have h1 := agree_upd (agree_upd ha src Val.empty) dst (σ0 src)
    rw [ha src] at h1
    exact ⟨h1, inj_transfer hi _ _ _ rfl⟩
  | seq _ _ ih1 ih2 =>
    intro Γ Δ hc ha hi
    cases hc with
    | seq h1 h2 =>
      obtain ⟨ha', hi'⟩ := ih1 h1 ha hi
      exact ih2 h2 ha' hi'
  | loop0 =>
    intro Γ Δ hc ha hi
    cases hc
    exact ⟨ha, hi⟩
  | loopS _ _ ih1 ih2 =>
    intro Γ Δ hc ha hi
    cases hc with
    | loop hb =>
      obtain ⟨ha', hi'⟩ := ih1 hb ha hi
      exact ih2 (Check.loop hb) ha' hi'
  | iteL _ ih =>
    intro Γ Δ hc ha hi
    cases hc with
    | ite h1 _ => exact ih h1 ha hi
  | iteR _ ih =>
    intro Γ Δ hc ha hi
    cases hc with
    | ite _ h2 => exact ih h2 ha hi
  | skip =>
    intro Γ Δ hc ha hi
    cases hc
    exact ⟨ha, hi⟩

/-- **Progress**: no execution of a well-typed statement gets stuck. A wait
always has a DMA to wait for, and a use always finds its buffer, which no DMA
owns. -/
theorem no_stuck {s : Stmt} {σ : Store} (h : Fail s σ) :
    ∀ {Γ Δ : Ctx}, Check s Γ Δ → Agree Γ σ → Inj σ → False := by
  induction h with
  | start hne =>
    intro Γ Δ hc ha hi
    cases hc with
    | start hΓ =>
      obtain ⟨p, hp⟩ := kind_buf ((ha _).trans hΓ)
      exact hne p hp
  | wait hne =>
    intro Γ Δ hc ha hi
    cases hc with
    | wait hΓ =>
      obtain ⟨p, hp⟩ := kind_dma ((ha _).trans hΓ)
      exact hne p hp
  | use hne =>
    intro Γ Δ hc ha hi
    cases hc with
    | use hΓ =>
      obtain ⟨p, hp⟩ := kind_buf ((ha _).trans hΓ)
      exact hne p hp
  | release hne =>
    intro Γ Δ hc ha hi
    cases hc with
    | release hΓ =>
      obtain ⟨p, hp⟩ := kind_buf ((ha _).trans hΓ)
      exact hne p hp
  | seq1 _ ih =>
    intro Γ Δ hc ha hi
    cases hc with
    | seq h1 _ => exact ih h1 ha hi
  | seq2 hex _ ih =>
    intro Γ Δ hc ha hi
    cases hc with
    | seq h1 h2 =>
      obtain ⟨ha', hi'⟩ := preservation hex h1 ha hi
      exact ih h2 ha' hi'
  | loop1 _ ih =>
    intro Γ Δ hc ha hi
    cases hc with
    | loop hb => exact ih hb ha hi
  | loop2 hex _ ih =>
    intro Γ Δ hc ha hi
    cases hc with
    | loop hb =>
      obtain ⟨ha', hi'⟩ := preservation hex hb ha hi
      exact ih (Check.loop hb) ha' hi'
  | iteL _ ih =>
    intro Γ Δ hc ha hi
    cases hc with
    | ite h1 _ => exact ih h1 ha hi
  | iteR _ ih =>
    intro Γ Δ hc ha hi
    cases hc with
    | ite _ h2 => exact ih h2 ha hi

/-- A buffer that a variable holds is in no DMA. -/
theorem no_use_while_in_flight {σ : Store} (hi : Inj σ) {x y p : Nat}
    (hx : σ x = .buf p) : σ y ≠ .dma p := by
  intro hy
  have := hi x y p (by simp [hx, Val.phys]) (by simp [hy, Val.phys])
  subst this
  rw [hx] at hy
  cases hy

/-- **Balance**: if the final type holds no DMA, no execution leaves one
unwaited. -/
theorem no_dma_left {s : Stmt} {σ σ' : Store} {Γ Δ : Ctx} (h : Exec s σ σ')
    (hc : Check s Γ Δ) (ha : Agree Γ σ) (hi : Inj σ) (clean : ∀ x, Δ x ≠ .dma) :
    ∀ x p, σ' x ≠ .dma p := by
  intro x p hx
  have := (preservation h hc ha hi).1 x
  rw [hx] at this
  exact clean x (by simpa [Val.kind] using this.symm)

/-! ## The rule on pipelines -/

private def cur := 0
private def nxt := 1
private def spare := 2
private def got := 3

/-- A double-buffered loop: while the DMA in `cur` runs, `spare` is filled by
the next one; the two names are swapped at the end of the body. -/
def body : Stmt :=
  seq (start nxt spare) <| seq (wait cur got) <| seq (use got) <|
  seq (move cur nxt) (move spare got)

/-- `cur` holds a DMA and `spare` an idle buffer; nothing else is live. -/
def pipelined : Ctx := fun x => if x = cur then .dma else if x = spare then .buf else .empty

theorem body_preserves_types : Check body pipelined pipelined := by
  have h := Check.seq (Check.start (d := nxt) (b := spare) (Γ := pipelined) (by simp [pipelined, spare, cur]))
    (Check.seq (Check.wait (d := cur) (b := got) (by simp [upd, pipelined, spare, cur, nxt]))
      (Check.seq (Check.use (b := got) (by simp [upd, pipelined, spare, cur, nxt, got]))
        (Check.seq (Check.move (dst := cur) (src := nxt))
          (Check.move (dst := spare) (src := got)))))
  have key : ∀ Δ : Ctx, Check body pipelined Δ → Δ = pipelined → Check body pipelined pipelined :=
    fun Δ h e => e ▸ h
  refine key _ h ?_
  funext x
  by_cases h0 : x = cur
  · subst h0; simp [pipelined, upd, cur, nxt, spare, got]
  · by_cases h1 : x = nxt
    · subst h1; simp [pipelined, upd, cur, nxt, spare, got]
    · by_cases h2 : x = spare
      · subst h2; simp [pipelined, upd, cur, nxt, spare, got]
      · by_cases h3 : x = got
        · subst h3; simp [pipelined, upd, cur, nxt, spare, got]
        · simp only [cur, nxt, spare, got] at h0 h1 h2 h3
          simp [pipelined, upd, cur, nxt, spare, got, h0, h1, h2, h3]

private def first := 4

/-- Two idle buffers. -/
def twoBuffers : Ctx := fun x => if x = first ∨ x = spare then .buf else .empty

/-- Nothing live. -/
def nothing : Ctx := fun _ => .empty

/-- Prologue (the first DMA), the loop of `n - 1` prefetching iterations (any
number, zero included), and the epilogue (the last wait, no prefetch). -/
def pipeline : Stmt :=
  seq (start cur first) <| seq (loop body) <|
  seq (wait cur got) <| seq (use got) <| seq (release got) (release spare)

theorem Check.to_ctx {s : Stmt} {Γ Δ Δ' : Ctx} (h : Check s Γ Δ) (e : Δ = Δ') :
    Check s Γ Δ' := e ▸ h

theorem after_prologue : upd (upd twoBuffers first .empty) cur .dma = pipelined := by
  funext x
  by_cases h0 : x = cur
  · subst h0; simp [pipelined, upd, cur]
  · by_cases h1 : x = first
    · subst h1; simp [pipelined, upd, twoBuffers, cur, first, spare]
    · by_cases h2 : x = spare
      · subst h2; simp [pipelined, upd, twoBuffers, cur, first, spare]
      · simp only [cur, first, spare] at h0 h1 h2
        simp [pipelined, upd, twoBuffers, cur, first, spare, h0, h1, h2]

theorem epilogue_typed :
    Check (seq (wait cur got) <| seq (use got) <| seq (release got) (release spare))
      pipelined nothing := by
  have h := Check.seq (Check.wait (d := cur) (b := got) (Γ := pipelined) (by simp [pipelined]))
    (Check.seq (Check.use (b := got) (by simp [upd, cur, got]))
      (Check.seq (Check.release (b := got) (by simp [upd, cur, got]))
        (Check.release (b := spare) (by simp [upd, cur, got, spare, pipelined]))))
  refine h.to_ctx ?_
  funext x
  by_cases h0 : x = cur
  · subst h0; simp [nothing, upd, cur, got, spare]
  · by_cases h1 : x = got
    · subst h1; simp [nothing, upd, cur, got, spare]
    · by_cases h2 : x = spare
      · subst h2; simp [nothing, upd, cur, got, spare, pipelined]
      · simp only [cur, got, spare] at h0 h1 h2
        simp [nothing, upd, pipelined, cur, got, spare, h0, h1, h2]

/-- The whole pipeline is typable, from two idle buffers to nothing live, so by
`no_dma_left` every execution (any trip count) ends with no DMA unwaited. -/
theorem pipeline_typed : Check pipeline twoBuffers nothing := by
  refine Check.seq (Δ := pipelined) ?_ (Check.seq (Δ := pipelined) ?_ epilogue_typed)
  · exact (Check.start (d := cur) (b := first) (Γ := twoBuffers)
      (by simp [twoBuffers, first, spare])).to_ctx after_prologue
  · exact Check.loop body_preserves_types

/-! ## What the rule rejects -/

/-- A `wait` with no DMA started is not typable. -/
theorem wait_without_start (Γ : Ctx) (d b : Var) (h : Γ d ≠ .dma) :
    ∀ Δ, ¬ Check (wait d b) Γ Δ := by
  intro Δ hc
  cases hc with
  | wait hd => exact h hd

theorem check_start {Γ Δ : Ctx} {d b : Var} (h : Check (start d b) Γ Δ) :
    Δ = upd (upd Γ b .empty) d .dma := by
  cases h; rfl

/-- `start` always changes the type of the buffer it takes. -/
theorem start_changes_type {Γ : Ctx} {d b : Var} (hb : Γ b = .buf)
    (e : Γ = upd (upd Γ b .empty) d .dma) : False := by
  have := congrFun e b
  by_cases hdb : b = d
  · subst hdb; simp at this; rw [hb] at this; cases this
  · rw [upd_other _ _ _ _ hdb] at this
    simp at this; rw [hb] at this; cases this

/-- A loop that starts a DMA and does not wait for it (so a DMA is left per
iteration) is not typable. -/
theorem leaking_loop (Γ : Ctx) (d b : Var) (h : Γ b = .buf) :
    ∀ Δ, ¬ Check (loop (start d b)) Γ Δ := by
  intro Δ hc
  cases hc with
  | loop hb => exact start_changes_type h (check_start hb)

/-- A prefetch guarded by a condition (the last iteration has nothing to
prefetch) is rejected: the arms end with different types. The rule is
conservative: a program that is safe at run time can fail to type, and the
loop must be peeled instead, as in `pipeline`. -/
theorem guarded_prefetch_rejected (Γ : Ctx) (d b : Var) (h : Γ b = .buf) :
    ∀ Δ, ¬ Check (ite (start d b) skip) Γ Δ := by
  intro Δ hc
  cases hc with
  | ite h1 h2 =>
    have e1 := check_start h1
    have e2 : Δ = Γ := by cases h2; rfl
    exact start_changes_type h (e2.symm.trans e1)

/-- Whatever the trip count of the loop, the pipeline neither gets stuck nor
leaves a DMA unwaited. -/
theorem pipeline_safe (σ : Store) (ha : Agree twoBuffers σ) (hi : Inj σ) :
    ¬ Fail pipeline σ ∧
      ∀ σ', Exec pipeline σ σ' → ∀ x p, σ' x ≠ .dma p := by
  refine ⟨fun hf => no_stuck hf pipeline_typed ha hi, fun σ' hex => ?_⟩
  exact no_dma_left hex pipeline_typed ha hi (by simp [nothing])

end DmaLoop

#print axioms DmaLoop.preservation
#print axioms DmaLoop.no_stuck
#print axioms DmaLoop.no_use_while_in_flight
#print axioms DmaLoop.no_dma_left
#print axioms DmaLoop.pipeline_safe
#print axioms DmaLoop.leaking_loop
#print axioms DmaLoop.guarded_prefetch_rejected
