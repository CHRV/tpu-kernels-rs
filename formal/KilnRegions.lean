import KilnTypes

/-! Regions of the typed Kiln frontend: `when`, `cond`, `for_range`, `while_loop`.

`KilnTypes.lean` types the straight-line part of a kernel.  This file adds the regions
(plan M3) and models what the builder does when a kernel body opens one:

* it opens a scope, builds the body once, and closes the scope on every path, errors
  included (R1 `bracket`);
* every value carries the scope that defined it, and a use is refused unless that scope
  is still open (`escaped`): an operation recorded in a region can use the values of the
  enclosing regions but never the ones of a closed region or of the other arm of an `if`
  (R3 `no_escape`, checked against an independent stack machine on the recorded events);
* loop carries and the two arms of an `if` must agree: kind and rank are rejected by the
  static judgment `chk` (R2 `carry_typed`), dtype and dimensions by the builder, and a
  well-typed region program makes the builder fail with a build-time class only
  (R4 `region_sound`: preservation and progress together);
* a store indexed by the induction variable of a loop with static bounds stays in the
  bounds of its buffer for every iteration (R7 `writes_in_bounds`).

A loop body is built ONCE, as `tpu-kernel` records it: there is no per-iteration
semantics to model, and the carry equality checked at build time is what makes every
iteration well typed.

NOT checked: the Rust closures and lifetimes (the types of `Kx::when` / `Kx::for_range`),
the unsafe re-entrant host that implements the scope stack (the Rust tests and a review cover it), DMAs and semaphores (`DmaLoop.lean`, `DmaLoop.tla`), values (only dtypes and shapes),
SMEM scalars (they take the same `lookup` path as tiles), the placement of constants, the
Mosaic text.  Dynamic bounds are not modelled: a store indexed by the induction variable of
a loop with run-time bounds is refused here (`dynBound`), while the device's memory checker
covers it in the real kernels.
-/
set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace KilnRegions

open KilnTypes

/-! ## Programs -/

/-- Rows `start + stride * i` to `start + stride * i + size` of a buffer, `i` the induction
variable of the innermost loop (`stride = 0`: a fixed window). -/
structure Win where
  start : Nat
  stride : Nat
  size : Nat
  deriving DecidableEq, Repr

/-- A kernel body with regions.  Values are numbered in the order they are defined (the
inputs first), a region's carries and results included; `Expr.var i` of `KilnTypes` is
value `i`. -/
inductive Prog where
  /-- Ends a region (or the kernel) giving these values. -/
  | yield (vs : List Nat)
  /-- A tile operation, defining the next value. -/
  | op (e : Expr) (k : Prog)
  /-- A device scalar of a kind, defining the next value (rank 0). -/
  | sc (kd : Kind) (k : Prog)
  /-- Stores value `x` into a window of buffer `buf`. -/
  | store (buf : Nat) (w : Win) (x : Nat) (k : Prog)
  /-- `if c { thn } else { els }`: both arms end in `yield`, the results are defined next. -/
  | ite (c : Nat) (thn els : Prog) (k : Prog)
  /-- A loop with static bounds `lo..hi` (`none`: run-time bounds, or `while`) carrying
  `init`: the body starts with the carries defined, its `yield` gives the next carries. -/
  | loop (bounds : Option (Nat × Nat)) (init : List Nat) (body : Prog) (k : Prog)

def _root_.KilnTypes.Expr.uses : Expr → List Nat
  | .var i => [i]
  | .full _ _ => []
  | .iota _ _ => []
  | .un _ a => a.uses
  | .bin _ a b => a.uses ++ b.uses
  | .cmp a b => a.uses ++ b.uses
  | .sel m a b => m.uses ++ a.uses ++ b.uses
  | .dot a b => a.uses ++ b.uses
  | .red _ a => a.uses
  | .bcast _ a => a.uses
  | .sq _ a => a.uses
  | .ex _ a => a.uses
  | .rs _ a => a.uses
  | .tr _ a => a.uses
  | .slice _ _ a => a.uses
  | .take _ idx a => idx.uses ++ a.uses
  | .cast _ a => a.uses
  | .bitc _ a => a.uses
  | .bcastS _ a => a.uses
  | .rollS _ _ a => a.uses

/-! ## Errors -/

/-- The errors of the builder.  `RErr.build` separates the ones a correct type rules out
(kind, rank, arity, an unbound value, a mask carried) from the ones the builder reports to
the user with a line (`escaped`, a dtype or a dimension that differs, a store out of
bounds, run-time bounds). -/
inductive RErr where
  | ty (e : Err)
  | escaped
  | condKind | maskCarry | arity | kindMis | rankMis
  | dtypeMis | dimsMis | oob | dynBound
  deriving DecidableEq, Repr

def RErr.build : RErr → Bool
  | .ty e => e.build
  | .escaped | .dtypeMis | .dimsMis | .oob | .dynBound => true
  | _ => false

/-! ## The builder state -/

/-- What the recorded kernel looks like to a scope check: values defined, values used,
scopes opened and closed. -/
inductive Ev where
  | def_ (i : Nat)
  | use (i : Nat)
  | open_ (scope : Nat)
  | close
  deriving DecidableEq, Repr

/-- A value and the scope that defined it. -/
structure Ent (α : Type) where
  scope : Nat
  v : α

/-- The builder: values (`env`, oldest first, never removed), the open scopes (innermost
first), the next scope tag, the bounds of the innermost loop (`none`: not in a loop;
`some none`: run-time bounds), the stores recorded with those bounds, and the events. -/
structure St (α : Type) where
  env : List (Ent α)
  opened : List Nat
  next : Nat
  iv : Option (Option (Nat × Nat))
  writes : List (Nat × Option (Nat × Nat) × Win)
  tr : List Ev

variable {α : Type}

/-- The scope new values belong to. -/
def St.cur (s : St α) : Nat := s.opened.headD 0

def St.push (s : St α) (v : α) : St α :=
  { s with env := s.env ++ [⟨s.cur, v⟩], tr := s.tr ++ [.def_ s.env.length] }

def St.useAll (s : St α) (is : List Nat) : St α :=
  { s with tr := s.tr ++ is.map Ev.use }

def St.enter (s : St α) : St α :=
  { s with opened := s.next :: s.opened, next := s.next + 1, tr := s.tr ++ [.open_ s.next] }

/-- Closes the scope opened since `s0`, whatever happened inside. -/
def St.leave (s s0 : St α) : St α :=
  { s with opened := s0.opened, iv := s0.iv, tr := s.tr ++ [.close] }

def lookup (s : St Val) (i : Nat) : Except RErr Val :=
  match s.env[i]? with
  | none => .error (.ty .unbound)
  | some e => if s.opened.contains e.scope then .ok e.v else .error .escaped

def lookups (s : St Val) : List Nat → Except RErr (List Val)
  | [] => .ok []
  | i :: is => (lookup s i).bind fun v => (lookups s is).bind fun vs => .ok (v :: vs)

/-- A value that exists but whose scope is closed. -/
def dead (s : St Val) (i : Nat) : Bool :=
  match s.env[i]? with
  | none => false
  | some e => !s.opened.contains e.scope

/-- `escaped` when one of the values `us` is out of scope (a value that does not exist is
left to `eval`, which reports it as `unbound`). -/
def liveAll (s : St Val) (us : List Nat) : Option RErr :=
  if us.any (dead s) then some .escaped else none

def scalarVal : Kind → Val
  | .float => ⟨.f32, []⟩
  | .int => ⟨.s32, []⟩
  | .uint => ⟨.u32, []⟩
  | .mask => ⟨.pred, []⟩

/-- Compares what a region yields with what it must give back. -/
def diff (a b : Val) : Option RErr :=
  if kindOf a.dt ≠ kindOf b.dt then some .kindMis
  else if a.dims.length ≠ b.dims.length then some .rankMis
  else if a.dt ≠ b.dt then some .dtypeMis
  else if a.dims ≠ b.dims then some .dimsMis
  else none

def diffAll : List Val → List Val → Option RErr
  | [], [] => none
  | a :: as, b :: bs => match diff a b with
    | some e => some e
    | none => diffAll as bs
  | _, _ => some .arity

/-- Checks a store against the bounds of its buffer (`bufs`: rows of each buffer); returns
the loop bounds the store was checked for. -/
def storeChk (bufs : Nat → Nat) (s : St Val) (buf : Nat) (w : Win) :
    Except RErr (Option (Nat × Nat)) :=
  if w.stride = 0 then
    (if w.start + w.size ≤ bufs buf then .ok none else .error .oob)
  else match s.iv with
    | none => .error .oob
    | some none => .error .dynBound
    | some (some (lo, hi)) =>
      if lo < hi then
        (if w.start + w.stride * (hi - 1) + w.size ≤ bufs buf then .ok (some (lo, hi))
         else .error .oob)
      else .ok (some (lo, hi))

/-- The builder: returns the state it ends in on every path (errors included) and the
values yielded.  Each region body is built once. -/
def build (bufs : Nat → Nat) : Prog → St Val → St Val × Except RErr (List Val)
  | .yield vs, s =>
    match lookups s vs with
    | .error e => (s, .error e)
    | .ok ys => (s.useAll vs, .ok ys)
  | .op e k, s =>
    match liveAll s e.uses with
    | some er => (s, .error er)
    | none =>
      match eval (s.env.map (·.v)) e with
      | .error er => (s, .error (.ty er))
      | .ok v => build bufs k ((s.useAll e.uses).push v)
  | .sc kd k, s => build bufs k (s.push (scalarVal kd))
  | .store buf w x k, s =>
    match lookup s x with
    | .error e => (s, .error e)
    | .ok v =>
      if kindOf v.dt = .mask then (s, .error (.ty .kindErr))
      else if v.dims.length < 1 then (s, .error (.ty .rankErr))
      else
        match storeChk bufs s buf w with
        | .error e => (s, .error e)
        | .ok range =>
          build bufs k { s.useAll [x] with writes := s.writes ++ [(buf, range, w)] }
  | .ite c thn els k, s =>
    match lookup s c with
    | .error e => (s, .error e)
    | .ok vc =>
      if vc.dt ≠ .pred ∨ vc.dims ≠ [] then (s, .error .condKind)
      else
        let s0 := s.useAll [c]
        match build bufs thn s0.enter with
        | (s1, .error e) => (s1.leave s0, .error e)
        | (s1, .ok y1) =>
          let s1 := s1.leave s0
          match build bufs els s1.enter with
          | (s2, .error e) => (s2.leave s1, .error e)
          | (s2, .ok y2) =>
            let s2 := s2.leave s1
            match diffAll y1 y2 with
            | some e => (s2, .error e)
            | none => build bufs k (y1.foldl St.push s2)
  | .loop b init body k, s =>
    match lookups s init with
    | .error e => (s, .error e)
    | .ok cv =>
      if cv.any (fun v => kindOf v.dt == .mask) then (s, .error .maskCarry)
      else
        let s0 := s.useAll init
        let s1 := cv.foldl St.push { s0.enter with iv := some b }
        match build bufs body s1 with
        | (s2, .error e) => (s2.leave s0, .error e)
        | (s2, .ok y) =>
          let s2 := s2.leave s0
          match diffAll cv y with
          | some e => (s2, .error e)
          | none => build bufs k (cv.foldl St.push s2)

/-! ## The static judgment (what the Rust type checker accepts) -/

/-- The types of the values `is`. -/
def tys (Γ : List STy) : List Nat → Option (List STy)
  | [] => some []
  | i :: is => (Γ[i]?).bind fun t => (tys Γ is).map fun ts => t :: ts

/-- Types a program: the types of all values defined (`Γ`, in the order of definition) and
of the values yielded.  An `if` needs a mask scalar and arms of one type; a loop carries
no mask and yields the types it was given. -/
def chk : Prog → List STy → Option (List STy × List STy)
  | .yield vs, Γ => (tys Γ vs).map fun ts => (Γ, ts)
  | .op e k, Γ => (infer Γ e).bind fun τ => chk k (Γ ++ [τ])
  | .sc kd k, Γ => chk k (Γ ++ [⟨0, kd⟩])
  | .store _ _ x k, Γ =>
    (Γ[x]?).bind fun τ => if τ.kind ≠ .mask ∧ 1 ≤ τ.rank then chk k Γ else none
  | .ite c thn els k, Γ =>
    if Γ[c]? = some ⟨0, .mask⟩ then
      (chk thn Γ).bind fun r1 => (chk els r1.1).bind fun r2 =>
        if r1.2 = r2.2 then chk k (r2.1 ++ r1.2) else none
    else none
  | .loop _ init body k, Γ =>
    (tys Γ init).bind fun ts =>
      if ts.all (fun t => t.kind != .mask) then
        (chk body (Γ ++ ts)).bind fun r => if r.2 = ts then chk k (r.1 ++ ts) else none
      else none

/-! ## R1, the bracket: every path closes what it opened -/

theorem push_opened (s : St α) (v : α) : (s.push v).opened = s.opened := rfl
theorem useAll_opened (s : St α) (is : List Nat) : (s.useAll is).opened = s.opened := rfl
theorem leave_opened (s s0 : St α) : (s.leave s0).opened = s0.opened := rfl
theorem foldl_push_opened (s : St α) (vs : List α) :
    (vs.foldl St.push s).opened = s.opened := by
  induction vs generalizing s with
  | nil => rfl
  | cons v vs ih => simp only [List.foldl, ih]; rfl

theorem bracket (bufs : Nat → Nat) :
    ∀ (p : Prog) (s : St Val), (build bufs p s).1.opened = s.opened := by
  intro p
  induction p with
  | yield vs => intro s; simp only [build]; repeat' split; all_goals rfl
  | op e k ih =>
    intro s; simp only [build]; repeat' split
    all_goals first | rfl | (rw [ih]; rfl)
  | sc kd k ih => intro s; simp only [build]; rw [ih]; rfl
  | store buf w x k ih =>
    intro s; simp only [build]; repeat' split
    all_goals first | rfl | (rw [ih]; rfl)
  | ite c thn els k iht ihe ihk =>
    intro s; simp only [build]; repeat' split
    all_goals first | rfl | (rw [ihk, foldl_push_opened]; rfl)
  | loop b init body k ihb ihk =>
    intro s; simp only [build]; repeat' split
    all_goals first | rfl | (rw [ihk, foldl_push_opened]; rfl)

/-! ## R2 and R4, `region_sound` -/

/-- The values of the builder have the types the static judgment gave them. -/
def Agree (s : St Val) (Γ : List STy) : Prop :=
  s.env.length = Γ.length ∧
    ∀ (i : Nat) (τ : STy), Γ[i]? = some τ → ∃ e, s.env[i]? = some e ∧ Matches e.v τ

def MatchesL : List Val → List STy → Prop
  | [], [] => True
  | v :: vs, t :: ts => Matches v t ∧ MatchesL vs ts
  | _, _ => False

theorem agree_env {s s' : St Val} {Γ : List STy} (h : s'.env = s.env) (ha : Agree s Γ) :
    Agree s' Γ := by
  unfold Agree at *; rw [h]; exact ha

theorem agree_push {s : St Val} {Γ : List STy} {v : Val} {τ : STy} (ha : Agree s Γ)
    (hm : Matches v τ) : Agree (s.push v) (Γ ++ [τ]) := by
  obtain ⟨hl, hg⟩ := ha
  refine ⟨by simp [St.push, hl], ?_⟩
  intro i t hi
  by_cases h : i < Γ.length
  · rw [List.getElem?_append_left h] at hi
    obtain ⟨e, he, hm'⟩ := hg i t hi
    refine ⟨e, ?_, hm'⟩
    show (s.env ++ _)[i]? = _
    rw [List.getElem?_append_left (hl ▸ h)]; exact he
  · have hge : Γ.length ≤ i := Nat.le_of_not_lt h
    rw [List.getElem?_append_right hge] at hi
    have hk : i - Γ.length = 0 := by
      cases h' : i - Γ.length with
      | zero => rfl
      | succ n => rw [h'] at hi; simp at hi
    rw [hk] at hi
    simp at hi
    subst hi
    have hi' : i = Γ.length := by omega
    refine ⟨⟨s.cur, v⟩, ?_, hm⟩
    show (s.env ++ _)[i]? = _
    rw [List.getElem?_append_right (by omega)]
    simp [hl, hi']

theorem agree_foldl {vs : List Val} :
    ∀ {s : St Val} {Γ : List STy} {ts : List STy},
      Agree s Γ → MatchesL vs ts → Agree (vs.foldl St.push s) (Γ ++ ts) := by
  induction vs with
  | nil =>
    intro s Γ ts ha hm
    cases ts with
    | nil => simpa using ha
    | cons => exact hm.elim
  | cons v vs ih =>
    intro s Γ ts ha hm
    cases ts with
    | nil => exact hm.elim
    | cons t ts =>
      obtain ⟨h1, h2⟩ := hm
      have := ih (agree_push ha h1) h2
      simpa [List.foldl, List.append_assoc] using this

theorem envOk_of_agree {s : St Val} {Γ : List STy} (ha : Agree s Γ) :
    EnvOk Γ (s.env.map (·.v)) := by
  intro i τ hi
  obtain ⟨e, he, hm⟩ := ha.2 i τ hi
  exact ⟨e.v, by simp [List.getElem?_map, he], hm⟩

theorem lookup_good {s : St Val} {Γ : List STy} {i : Nat} {τ : STy} (ha : Agree s Γ)
    (hi : Γ[i]? = some τ) :
    (∃ v, lookup s i = .ok v ∧ Matches v τ) ∨ lookup s i = .error .escaped := by
  obtain ⟨e, he, hm⟩ := ha.2 i τ hi
  unfold lookup; rw [he]; simp only; split
  · left; exact ⟨e.v, rfl, hm⟩
  · right; rfl

theorem lookups_good {s : St Val} {Γ : List STy} (ha : Agree s Γ) :
    ∀ (is : List Nat) (ts : List STy), tys Γ is = some ts →
      (∃ vs, lookups s is = .ok vs ∧ MatchesL vs ts) ∨ lookups s is = .error .escaped := by
  intro is
  induction is with
  | nil =>
    intro ts h
    simp [tys] at h
    subst h
    left; exact ⟨[], rfl, trivial⟩
  | cons i is ih =>
    intro ts h
    simp only [tys] at h
    obtain ⟨t, ht, h⟩ := Option.bind_eq_some_iff.1 h
    obtain ⟨ts', hts', h⟩ := Option.map_eq_some_iff.1 h
    subst h
    rcases lookup_good ha ht with ⟨v, hv, hm⟩ | he
    · rcases ih ts' hts' with ⟨vs, hvs, hms⟩ | he
      · left; exact ⟨v :: vs, by simp [lookups, hv, hvs, Except.bind], hm, hms⟩
      · right; simp [lookups, hv, he, Except.bind]
    · right; simp [lookups, he, Except.bind]

theorem diff_good {a b : Val} {τ : STy} (ha : Matches a τ) (hb : Matches b τ) :
    diff a b = none ∨ ∃ e, diff a b = some e ∧ e.build = true := by
  obtain ⟨ka, ra⟩ := ha
  obtain ⟨kb, rb⟩ := hb
  unfold diff
  simp only [ka, kb, ra, rb, ne_eq, not_true_eq_false, if_false]
  split
  · right; exact ⟨_, rfl, rfl⟩
  · split
    · right; exact ⟨_, rfl, rfl⟩
    · left; rfl

theorem diffAll_good :
    ∀ {a b : List Val} {ts : List STy}, MatchesL a ts → MatchesL b ts →
      diffAll a b = none ∨ ∃ e, diffAll a b = some e ∧ e.build = true := by
  intro a
  induction a with
  | nil =>
    intro b ts ha hb
    cases ts with
    | nil => cases b with
      | nil => left; rfl
      | cons => exact hb.elim
    | cons => exact ha.elim
  | cons x a ih =>
    intro b ts ha hb
    cases ts with
    | nil => exact ha.elim
    | cons t ts =>
      cases b with
      | nil => exact hb.elim
      | cons y b =>
        obtain ⟨hx, ha⟩ := ha
        obtain ⟨hy, hb⟩ := hb
        simp only [diffAll]
        rcases diff_good hx hy with h | ⟨e, h, hbuild⟩
        · rw [h]; exact ih ha hb
        · rw [h]; right; exact ⟨e, rfl, hbuild⟩

theorem liveAll_build {s : St Val} {us : List Nat} {er : RErr} (h : liveAll s us = some er) :
    er.build = true := by
  unfold liveAll at h
  split at h
  · injection h with h; subst h; rfl
  · cases h

theorem storeChk_build {bufs : Nat → Nat} {s : St Val} {buf : Nat} {w : Win} {e : RErr}
    (h : storeChk bufs s buf w = .error e) : e.build = true := by
  unfold storeChk at h
  repeat' split at h
  all_goals (cases h; try rfl)

theorem mask_dt {d : DType} (h : kindOf d = .mask) : d = .pred := by
  cases d <;> simp [kindOf] at h ⊢

theorem any_mask_false :
    ∀ {cv : List Val} {cts : List STy}, MatchesL cv cts →
      cts.all (fun t => t.kind != .mask) = true → (cv.any fun v => kindOf v.dt == .mask) = false := by
  intro cv
  induction cv with
  | nil => intro cts _ _; rfl
  | cons v cv ih =>
    intro cts hm hall
    cases cts with
    | nil => exact hm.elim
    | cons t cts =>
      obtain ⟨hv, hm⟩ := hm
      simp only [List.all_cons, Bool.and_eq_true] at hall
      simp only [List.any_cons, Bool.or_eq_false_iff]
      refine ⟨?_, ih hm hall.2⟩
      have := hall.1
      rw [hv.1]
      simpa using this

theorem scalarVal_matches (kd : Kind) : Matches (scalarVal kd) ⟨0, kd⟩ := by
  cases kd <;> simp [Matches, scalarVal, kindOf]

/-- What `region_sound` says about a builder run. -/
def Sound (r : St Val × Except RErr (List Val)) (Γ' : List STy) (ts : List STy) : Prop :=
  (∃ ys, r.2 = .ok ys ∧ Agree r.1 Γ' ∧ MatchesL ys ts) ∨ (∃ e, r.2 = .error e ∧ e.build = true)

/-- R2 `carry_typed` and R4, preservation and progress together.  When the static judgment
accepts a program and the builder's values have the types it assumed, the builder either
returns values of the types `chk` computed (so the carries of a loop and the arms of an `if`
have the same kind and rank on every path) or fails with a class that a correct kernel can
reach: never a kind, a rank, an arity, a mask carried or an unbound value. -/
theorem region_sound (bufs : Nat → Nat) :
    ∀ (p : Prog) (s : St Val) (Γ Γ' ts : List STy), chk p Γ = some (Γ', ts) → Agree s Γ →
      Sound (build bufs p s) Γ' ts := by
  intro p
  induction p with
  | yield vs =>
    intro s Γ Γ' ts hc ha
    simp only [chk] at hc
    obtain ⟨ts0, h0, h⟩ := Option.map_eq_some_iff.1 hc
    obtain ⟨hΓ, hts⟩ := Prod.mk.inj h
    subst hΓ hts
    rcases lookups_good ha vs _ h0 with ⟨ys, hys, hm⟩ | he
    · left; refine ⟨ys, ?_⟩; simp only [build, hys]; exact ⟨trivial, agree_env rfl ha, hm⟩
    · right; simp only [build, he]; exact ⟨_, rfl, rfl⟩
  | op e k ih =>
    intro s Γ Γ' ts hc ha
    simp only [chk] at hc
    obtain ⟨τ, hτ, hc⟩ := Option.bind_eq_some_iff.1 hc
    simp only [build]
    split
    · rename_i er h
      right; exact ⟨er, rfl, liveAll_build h⟩
    · have hs := sound (envOk_of_agree ha) e τ hτ
      split
      · rename_i er h
        rw [h] at hs
        right; exact ⟨_, rfl, hs⟩
      · rename_i v h
        rw [h] at hs
        exact ih _ _ Γ' ts hc (agree_push (agree_env rfl ha) hs)
  | sc kd k ih =>
    intro s Γ Γ' ts hc ha
    simp only [chk] at hc
    simp only [build]
    exact ih _ _ Γ' ts hc (agree_push ha (scalarVal_matches kd))
  | store buf w x k ih =>
    intro s Γ Γ' ts hc ha
    simp only [chk] at hc
    obtain ⟨τ, hτ, hc⟩ := Option.bind_eq_some_iff.1 hc
    split at hc
    · rename_i hcond
      rcases lookup_good ha hτ with ⟨v, hv, hm⟩ | he
      · simp only [build, hv]
        rw [if_neg (by rw [hm.1]; exact hcond.1), if_neg (by rw [hm.2]; exact Nat.not_lt.2 hcond.2)]
        split
        · rename_i e h
          right; exact ⟨e, rfl, storeChk_build h⟩
        · exact ih _ Γ Γ' ts hc (agree_env rfl ha)
      · right; simp only [build, he]; exact ⟨_, rfl, rfl⟩
    · cases hc
  | ite c thn els k iht ihe ihk =>
    intro s Γ Γ' ts hc ha
    simp only [chk] at hc
    split at hc
    · rename_i hcnd
      obtain ⟨r1, hr1, hc⟩ := Option.bind_eq_some_iff.1 hc
      obtain ⟨r2, hr2, hc⟩ := Option.bind_eq_some_iff.1 hc
      split at hc
      · rename_i heq
        rcases lookup_good ha hcnd with ⟨vc, hvc, hmc⟩ | he
        · simp only [build, hvc]
          have hcond : ¬ (vc.dt ≠ DType.pred ∨ vc.dims ≠ []) := by
            have h1 := mask_dt hmc.1
            have h2 := List.eq_nil_of_length_eq_zero hmc.2
            simp [h1, h2]
          rw [if_neg hcond]
          have h1 := iht ((s.useAll [c]).enter) Γ r1.1 r1.2 hr1 (agree_env rfl ha)
          cases hb1 : build bufs thn (s.useAll [c]).enter with
          | mk s1 r1' =>
            rw [hb1] at h1
            rcases h1 with ⟨y1, hy1, hag1, hm1⟩ | ⟨e, he1, hbuild⟩
            · simp only at hy1
              subst hy1
              simp only
              have h2 := ihe ((s1.leave (s.useAll [c])).enter) r1.1 r2.1 r2.2 hr2
                (agree_env rfl hag1)
              cases hb2 : build bufs els (s1.leave (s.useAll [c])).enter with
              | mk s2 r2' =>
                rw [hb2] at h2
                rcases h2 with ⟨y2, hy2, hag2, hm2⟩ | ⟨e, he2, hbuild⟩
                · simp only at hy2
                  subst hy2
                  simp only
                  rw [← heq] at hm2
                  rcases diffAll_good hm1 hm2 with hd | ⟨e, hd, hbuild⟩
                  · rw [hd]
                    exact ihk _ (r2.1 ++ r1.2) Γ' ts hc (agree_foldl (agree_env rfl hag2) hm1)
                  · rw [hd]; right; exact ⟨e, rfl, hbuild⟩
                · simp only at he2
                  subst he2
                  right; exact ⟨_, rfl, hbuild⟩
            · simp only at he1
              subst he1
              right; exact ⟨_, rfl, hbuild⟩
        · right; simp only [build, he]; exact ⟨_, rfl, rfl⟩
      · cases hc
    · cases hc
  | loop b init body k ihb ihk =>
    intro s Γ Γ' ts hc ha
    simp only [chk] at hc
    obtain ⟨cts, hct, hc⟩ := Option.bind_eq_some_iff.1 hc
    split at hc
    · rename_i hall
      obtain ⟨r, hr, hc⟩ := Option.bind_eq_some_iff.1 hc
      split at hc
      · rename_i heq
        rcases lookups_good ha init cts hct with ⟨cv, hcv, hmcv⟩ | he
        · simp only [build, hcv]
          rw [if_neg (by rw [any_mask_false hmcv hall]; simp)]
          have hs1 := agree_foldl (agree_env (s := s)
            (s' := { (s.useAll init).enter with iv := some b }) rfl ha) hmcv
          have h1 := ihb _ (Γ ++ cts) r.1 r.2 hr hs1
          cases hb : build bufs body (cv.foldl St.push { (s.useAll init).enter with iv := some b }) with
          | mk s2 r' =>
            rw [hb] at h1
            rcases h1 with ⟨y, hy, hag, hm⟩ | ⟨e, he1, hbuild⟩
            · simp only at hy
              subst hy
              simp only
              rw [heq] at hm
              rcases diffAll_good hmcv hm with hd | ⟨e, hd, hbuild⟩
              · rw [hd]
                exact ihk _ (r.1 ++ cts) Γ' ts hc (agree_foldl (agree_env rfl hag) hmcv)
              · rw [hd]; right; exact ⟨e, rfl, hbuild⟩
            · simp only at he1
              subst he1
              right; exact ⟨_, rfl, hbuild⟩
        · right; simp only [build, he]; exact ⟨_, rfl, rfl⟩
      · cases hc
    · cases hc

/-! ## R3, no escape: the recorded events form a well-scoped program

An independent reading of what the builder recorded.  A stack machine keeps, for every open
scope, the values defined in it; a `use` is valid if some open scope holds the value, and a
`close` cannot close the kernel's own scope.  The builder's tags and the machine's frames
are two accounts of the same thing: the theorem says they agree. -/

/-- One frame per open scope, innermost first: the tag and the values defined in it. -/
abbrev Stack := List (Nat × List Nat)

def step : Stack → Ev → Option Stack
  | (t, fr) :: rest, .def_ i => some ((t, i :: fr) :: rest)
  | [], .def_ _ => none
  | st, .use i => if st.any (fun f => f.2.contains i) then some st else none
  | st, .open_ t => some ((t, []) :: st)
  | _ :: f :: rest, .close => some (f :: rest)
  | _, .close => none

def runEv : List Ev → Stack → Option Stack
  | [], st => some st
  | e :: es, st => (step st e).bind (runEv es)

theorem runEv_append (a b : List Ev) (st : Stack) :
    runEv (a ++ b) st = (runEv a st).bind (runEv b) := by
  induction a generalizing st with
  | nil => rfl
  | cons e es ih =>
    simp only [List.cons_append, runEv]
    cases step st e with
    | none => rfl
    | some st' => exact ih st'

/-- The builder's scopes and the machine's frames agree: the same tags, every value of an
open scope is in that scope's frame, and tags are fresh. -/
structure Sim (s : St Val) (st : Stack) : Prop where
  tags : st.map Prod.fst = s.opened
  held : ∀ (i : Nat) (e : Ent Val), s.env[i]? = some e → s.opened.contains e.scope = true →
    ∃ fr, (e.scope, fr) ∈ st ∧ i ∈ fr
  fresh_open : ∀ t ∈ s.opened, t < s.next
  fresh_env : ∀ e ∈ s.env, e.scope < s.next
  root : s.opened ≠ []

/-! ### Lemmas on evaluation and lookups -/

theorem bind_ok {ε α β : Type} {x : Except ε α} {f : α → Except ε β} {b : β}
    (h : x.bind f = .ok b) : ∃ a, x = .ok a ∧ f a = .ok b := by
  cases x with
  | error e => cases h
  | ok a => exact ⟨a, rfl, h⟩

/-- A tile operation that the builder evaluates found every value it uses. -/
theorem eval_bound (env : List Val) : ∀ (e : Expr) (v : Val), eval env e = .ok v →
    ∀ i ∈ e.uses, ∃ x, env[i]? = some x := by
  intro e
  induction e with
  | var j =>
    intro v h i hi
    simp only [Expr.uses, List.mem_singleton] at hi
    subst hi
    simp only [eval] at h
    split at h
    · rename_i x hx; exact ⟨x, hx⟩
    · cases h
  | full dt dims => intro v h i hi; simp [Expr.uses] at hi
  | iota dims axis => intro v h i hi; simp [Expr.uses] at hi
  | un op a ih =>
    intro v h i hi
    simp only [eval] at h
    obtain ⟨va, hva, _⟩ := bind_ok h
    exact ih va hva i hi
  | bin op a b iha ihb =>
    intro v h i hi
    simp only [eval] at h
    obtain ⟨va, hva, h⟩ := bind_ok h
    obtain ⟨vb, hvb, _⟩ := bind_ok h
    simp only [Expr.uses, List.mem_append] at hi
    rcases hi with hi | hi
    · exact iha va hva i hi
    · exact ihb vb hvb i hi
  | cmp a b iha ihb =>
    intro v h i hi
    simp only [eval] at h
    obtain ⟨va, hva, h⟩ := bind_ok h
    obtain ⟨vb, hvb, _⟩ := bind_ok h
    simp only [Expr.uses, List.mem_append] at hi
    rcases hi with hi | hi
    · exact iha va hva i hi
    · exact ihb vb hvb i hi
  | sel m a b ihm iha ihb =>
    intro v h i hi
    simp only [eval] at h
    obtain ⟨vm, hvm, h⟩ := bind_ok h
    obtain ⟨va, hva, h⟩ := bind_ok h
    obtain ⟨vb, hvb, _⟩ := bind_ok h
    simp only [Expr.uses, List.mem_append] at hi
    rcases hi with (hi | hi) | hi
    · exact ihm vm hvm i hi
    · exact iha va hva i hi
    · exact ihb vb hvb i hi
  | dot a b iha ihb =>
    intro v h i hi
    simp only [eval] at h
    obtain ⟨va, hva, h⟩ := bind_ok h
    obtain ⟨vb, hvb, _⟩ := bind_ok h
    simp only [Expr.uses, List.mem_append] at hi
    rcases hi with hi | hi
    · exact iha va hva i hi
    · exact ihb vb hvb i hi
  | red axis a ih =>
    intro v h i hi
    simp only [eval] at h
    obtain ⟨va, hva, _⟩ := bind_ok h
    exact ih va hva i hi
  | bcast dims a ih =>
    intro v h i hi
    simp only [eval] at h
    obtain ⟨va, hva, _⟩ := bind_ok h
    exact ih va hva i hi
  | sq axis a ih =>
    intro v h i hi
    simp only [eval] at h
    obtain ⟨va, hva, _⟩ := bind_ok h
    exact ih va hva i hi
  | ex axis a ih =>
    intro v h i hi
    simp only [eval] at h
    obtain ⟨va, hva, _⟩ := bind_ok h
    exact ih va hva i hi
  | rs dims a ih =>
    intro v h i hi
    simp only [eval] at h
    obtain ⟨va, hva, _⟩ := bind_ok h
    exact ih va hva i hi
  | tr perm a ih =>
    intro v h i hi
    simp only [eval] at h
    obtain ⟨va, hva, _⟩ := bind_ok h
    exact ih va hva i hi
  | slice start size a ih =>
    intro v h i hi
    simp only [eval] at h
    obtain ⟨va, hva, _⟩ := bind_ok h
    exact ih va hva i hi
  | take axis idx a ihi iha =>
    intro v h i hi
    simp only [eval] at h
    obtain ⟨vi, hvi, h⟩ := bind_ok h
    obtain ⟨va, hva, _⟩ := bind_ok h
    simp only [Expr.uses, List.mem_append] at hi
    rcases hi with hi | hi
    · exact ihi vi hvi i hi
    · exact iha va hva i hi
  | cast dt a ih =>
    intro v h i hi
    simp only [eval] at h
    obtain ⟨va, hva, _⟩ := bind_ok h
    exact ih va hva i hi
  | bitc dt a ih =>
    intro v h i hi
    simp only [eval] at h
    obtain ⟨va, hva, _⟩ := bind_ok h
    exact ih va hva i hi
  | bcastS s a ih =>
    intro v h i hi
    simp only [eval] at h
    obtain ⟨sv, _, h⟩ := bind_ok h
    obtain ⟨va, hva, _⟩ := bind_ok h
    exact ih va hva i hi
  | rollS s axis a ih =>
    intro v h i hi
    simp only [eval] at h
    obtain ⟨sv, _, h⟩ := bind_ok h
    obtain ⟨va, hva, _⟩ := bind_ok h
    exact ih va hva i hi

/-! ### R7, the stores of a loop stay in bounds -/

/-- A recorded store is in the bounds of its buffer for every iteration of the loop it was
checked for. -/
def InB (bufs : Nat → Nat) (x : Nat × Option (Nat × Nat) × Win) : Prop :=
  match x.2.1 with
  | none => x.2.2.start + x.2.2.size ≤ bufs x.1
  | some (lo, hi) =>
    ∀ i, lo ≤ i → i < hi → x.2.2.start + x.2.2.stride * i + x.2.2.size ≤ bufs x.1

def InBoundsAll (bufs : Nat → Nat) (ws : List (Nat × Option (Nat × Nat) × Win)) : Prop :=
  ∀ x ∈ ws, InB bufs x

theorem storeChk_inb {bufs : Nat → Nat} {s : St Val} {buf : Nat} {w : Win}
    {range : Option (Nat × Nat)} (h : storeChk bufs s buf w = .ok range) :
    InB bufs (buf, range, w) := by
  unfold storeChk at h
  split at h
  · split at h
    · cases h; assumption
    · cases h
  · split at h
    · cases h
    · cases h
    · rename_i lo hi _
      split at h
      · split at h
        · cases h
          rename_i hb
          intro i hlo hhi
          have h1 := Nat.mul_le_mul_left w.stride (show i ≤ hi - 1 by omega)
          show w.start + w.stride * i + w.size ≤ bufs buf
          generalize w.stride * i = a at *
          generalize w.stride * (hi - 1) = b at *
          omega
        · cases h
      · cases h
        intro i hlo hhi
        omega

/-! ### The invariant -/

def Inv (bufs : Nat → Nat) (S0 : Stack) (s : St Val) (st : Stack) : Prop :=
  Sim s st ∧ runEv s.tr S0 = some st ∧ InBoundsAll bufs s.writes

theorem runEv_uses {st : Stack} :
    ∀ {is : List Nat}, (∀ i ∈ is, st.any (fun f => f.2.contains i) = true) →
      runEv (is.map Ev.use) st = some st := by
  intro is
  induction is with
  | nil => intro _; rfl
  | cons i is ih =>
    intro h
    have hi := h i (List.mem_cons_self ..)
    have := ih (fun j hj => h j (List.mem_cons_of_mem _ hj))
    simp only [List.map_cons, runEv, step, hi, if_true, Option.bind_some]
    exact this

theorem held_any {s : St Val} {st : Stack} (hs : Sim s st) {i : Nat} {e : Ent Val}
    (he : s.env[i]? = some e) (hl : s.opened.contains e.scope = true) :
    st.any (fun f => f.2.contains i) = true := by
  obtain ⟨fr, hmem, hi⟩ := hs.held i e he hl
  rw [List.any_eq_true]
  exact ⟨(e.scope, fr), hmem, by simpa using hi⟩

theorem sim_congr {s s' : St Val} {st : Stack} (he : s'.env = s.env) (ho : s'.opened = s.opened)
    (hn : s'.next = s.next) (h : Sim s st) : Sim s' st := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [ho]; exact h.tags
  · intro i e hi hl; rw [he] at hi; rw [ho] at hl; exact h.held i e hi hl
  · intro t ht; rw [ho] at ht; rw [hn]; exact h.fresh_open t ht
  · intro e hm; rw [he] at hm; rw [hn]; exact h.fresh_env e hm
  · rw [ho]; exact h.root

theorem inv_useAll {bufs S0} {s : St Val} {st : Stack} (h : Inv bufs S0 s st) {is : List Nat}
    (hu : ∀ i ∈ is, st.any (fun f => f.2.contains i) = true) : Inv bufs S0 (s.useAll is) st := by
  obtain ⟨hs, hr, hw⟩ := h
  refine ⟨sim_congr (s := s) (s' := s.useAll is) rfl rfl rfl hs, ?_, hw⟩
  show runEv (s.tr ++ is.map Ev.use) S0 = some st
  rw [runEv_append, hr]
  exact runEv_uses hu

theorem inv_push {bufs S0} {s : St Val} {st : Stack} (h : Inv bufs S0 s st) (v : Val) :
    ∃ st', Inv bufs S0 (s.push v) st' := by
  obtain ⟨hs, hr, hw⟩ := h
  cases st with
  | nil => exact absurd (by simpa using hs.tags.symm) hs.root
  | cons top rest =>
    obtain ⟨t, fr⟩ := top
    have htags : t :: rest.map Prod.fst = s.opened := by simpa using hs.tags
    have ht : s.cur = t := by simp [St.cur, ← htags]
    have htn : t < s.next := hs.fresh_open t (by rw [← htags]; exact List.mem_cons_self ..)
    refine ⟨(t, s.env.length :: fr) :: rest, ⟨?_, ?_, ?_, ?_, hs.root⟩, ?_, hw⟩
    · exact htags
    · intro i e he hl
      by_cases hi : i < s.env.length
      · have he' : s.env[i]? = some e := by
          have : (s.push v).env[i]? = (s.env ++ [⟨s.cur, v⟩])[i]? := rfl
          rw [this, List.getElem?_append_left hi] at he; exact he
        obtain ⟨fr0, hmem, hin⟩ := hs.held i e he' hl
        rcases List.mem_cons.1 hmem with h0 | h0
        · obtain ⟨h1, h2⟩ := Prod.mk.inj h0
          subst h1; subst h2
          exact ⟨_, List.mem_cons_self .., List.mem_cons_of_mem _ hin⟩
        · exact ⟨fr0, List.mem_cons_of_mem _ h0, hin⟩
      · have hge : s.env.length ≤ i := Nat.le_of_not_lt hi
        have : (s.push v).env[i]? = (s.env ++ [⟨s.cur, v⟩])[i]? := rfl
        rw [this, List.getElem?_append_right hge] at he
        have hk : i - s.env.length = 0 := by
          cases h' : i - s.env.length with
          | zero => rfl
          | succ n => rw [h'] at he; simp at he
        rw [hk] at he
        simp at he
        subst he
        have hi' : i = s.env.length := by omega
        refine ⟨s.env.length :: fr, ?_, ?_⟩
        · simp only [ht]; exact List.mem_cons_self ..
        · simp [hi']
    · exact hs.fresh_open
    · intro e he
      change e ∈ s.env ++ [⟨s.cur, v⟩] at he
      rcases List.mem_append.1 he with h0 | h0
      · exact hs.fresh_env e h0
      · rw [List.mem_singleton] at h0; subst h0; simp only [ht]; exact htn
    · show runEv (s.tr ++ [Ev.def_ s.env.length]) S0 = _
      rw [runEv_append, hr]
      rfl

theorem contains_mem {l : List Nat} {x : Nat} : l.contains x = true ↔ x ∈ l := by simp

theorem inv_enter {bufs S0} {s : St Val} {st : Stack} (h : Inv bufs S0 s st) :
    Inv bufs S0 s.enter ((s.next, []) :: st) := by
  obtain ⟨hs, hr, hw⟩ := h
  refine ⟨⟨?_, ?_, ?_, ?_, ?_⟩, ?_, hw⟩
  · show s.next :: st.map Prod.fst = s.next :: s.opened
    rw [hs.tags]
  · intro i e he hl
    have hne : e.scope ≠ s.next := Nat.ne_of_lt (hs.fresh_env e (List.mem_of_getElem? he))
    have hl' : s.opened.contains e.scope = true := by
      rw [contains_mem] at hl ⊢
      rcases List.mem_cons.1 hl with h0 | h0
      · exact absurd h0 hne
      · exact h0
    obtain ⟨fr, hmem, hin⟩ := hs.held i e he hl'
    exact ⟨fr, List.mem_cons_of_mem _ hmem, hin⟩
  · intro t ht
    rcases List.mem_cons.1 ht with h0 | h0
    · show t < s.next + 1; omega
    · have := hs.fresh_open t h0
      show t < s.next + 1; omega
  · intro e he
    have := hs.fresh_env e he
    show e.scope < s.next + 1; omega
  · show s.next :: s.opened ≠ []
    exact List.cons_ne_nil _ _
  · show runEv (s.tr ++ [Ev.open_ s.next]) S0 = _
    rw [runEv_append, hr]
    simp [runEv, step]

/-- Leaving a region: `s1` is the state at the end of the body, `s0` the one before it was
opened. -/
theorem inv_leave {bufs S0} {s0 s1 : St Val} {st0 st1 : Stack} (h0 : Inv bufs S0 s0 st0)
    (h1 : Inv bufs S0 s1 st1) (ho : s1.opened = s0.next :: s0.opened)
    (hn : s0.next + 1 ≤ s1.next) :
    ∃ st', Inv bufs S0 (s1.leave s0) st' := by
  obtain ⟨hs1, hr1, hw1⟩ := h1
  obtain ⟨hs0, _, _⟩ := h0
  cases st1 with
  | nil => exact absurd (by simpa using hs1.tags.symm) hs1.root
  | cons top rest =>
    obtain ⟨t, fr⟩ := top
    have htags : t :: rest.map Prod.fst = s0.next :: s0.opened := by
      have := hs1.tags
      rw [ho] at this
      simpa using this
    obtain ⟨ht, hrest⟩ := List.cons.inj htags
    subst ht
    cases rest with
    | nil => exact absurd (by simpa using hrest.symm) hs0.root
    | cons f rest' =>
      refine ⟨f :: rest', ⟨?_, ?_, ?_, ?_, hs0.root⟩, ?_, hw1⟩
      · exact hrest
      · intro i e he hl
        have hl' : s1.opened.contains e.scope = true := by
          rw [contains_mem] at hl ⊢
          rw [ho]; exact List.mem_cons_of_mem _ hl
        obtain ⟨fr', hmem, hin⟩ := hs1.held i e he hl'
        have hlt : e.scope < s0.next := hs0.fresh_open e.scope (contains_mem.1 hl)
        rcases List.mem_cons.1 hmem with h0 | h0
        · exact absurd (congrArg Prod.fst h0) (Nat.ne_of_lt hlt)
        · exact ⟨fr', h0, hin⟩
      · intro t ht
        have := hs0.fresh_open t ht
        show t < s1.next; omega
      · exact hs1.fresh_env
      · show runEv (s1.tr ++ [Ev.close]) S0 = _
        rw [runEv_append, hr1]
        rfl

theorem lookup_live {s : St Val} {i : Nat} {v : Val} (h : lookup s i = .ok v) :
    ∃ e, s.env[i]? = some e ∧ s.opened.contains e.scope = true := by
  unfold lookup at h
  split at h
  · cases h
  · rename_i e he
    split at h
    · rename_i hl; exact ⟨e, he, hl⟩
    · cases h

theorem lookups_live {s : St Val} :
    ∀ {is : List Nat} {ys : List Val}, lookups s is = .ok ys →
      ∀ i ∈ is, ∃ e, s.env[i]? = some e ∧ s.opened.contains e.scope = true := by
  intro is
  induction is with
  | nil => intro ys _ i hi; cases hi
  | cons j is ih =>
    intro ys h i hi
    simp only [lookups] at h
    obtain ⟨v, hv, h⟩ := bind_ok h
    obtain ⟨vs, hvs, _⟩ := bind_ok h
    rcases List.mem_cons.1 hi with h0 | h0
    · subst h0; exact lookup_live hv
    · exact ih hvs i h0

theorem liveAll_none {s : St Val} {us : List Nat} (h : liveAll s us = none) :
    ∀ i ∈ us, ∀ ent, s.env[i]? = some ent → s.opened.contains ent.scope = true := by
  intro i hi ent hent
  unfold liveAll at h
  split at h
  · cases h
  · rename_i hany
    have hdead : dead s i = false := by
      cases hd : dead s i
      · rfl
      · exact absurd (List.any_eq_true.2 ⟨i, hi, hd⟩) hany
    unfold dead at hdead
    rw [hent] at hdead
    simpa using hdead

theorem foldl_push_next (s : St α) (vs : List α) : (vs.foldl St.push s).next = s.next := by
  induction vs generalizing s with
  | nil => rfl
  | cons v vs ih => simp only [List.foldl, ih]; rfl

theorem inv_foldl {bufs S0} (vs : List Val) :
    ∀ {s : St Val} {st : Stack}, Inv bufs S0 s st → ∃ st', Inv bufs S0 (vs.foldl St.push s) st' := by
  induction vs with
  | nil => intro s st h; exact ⟨st, h⟩
  | cons v vs ih =>
    intro s st h
    obtain ⟨st1, h1⟩ := inv_push h v
    exact ih h1

theorem inv_writes {bufs S0} {s : St Val} {st : Stack} (h : Inv bufs S0 s st)
    {wr : Nat × Option (Nat × Nat) × Win} (hwr : InB bufs wr) :
    Inv bufs S0 { s with writes := s.writes ++ [wr] } st := by
  obtain ⟨hs, hr, hw⟩ := h
  refine ⟨sim_congr (s := s) (s' := { s with writes := s.writes ++ [wr] }) rfl rfl rfl hs, hr, ?_⟩
  intro x hx
  rcases List.mem_append.1 hx with h0 | h0
  · exact hw x h0
  · rw [List.mem_singleton] at h0; subst h0; exact hwr

theorem inv_iv {bufs S0} {s : St Val} {st : Stack} (h : Inv bufs S0 s st)
    (b : Option (Nat × Nat)) : Inv bufs S0 { s with iv := some b } st := by
  obtain ⟨hs, hr, hw⟩ := h
  exact ⟨sim_congr (s := s) (s' := { s with iv := some b }) rfl rfl rfl hs, hr, hw⟩

theorem uses_held {bufs S0} {s : St Val} {st : Stack} (h : Inv bufs S0 s st) {is : List Nat}
    (hl : ∀ i ∈ is, ∃ e, s.env[i]? = some e ∧ s.opened.contains e.scope = true) :
    ∀ i ∈ is, st.any (fun f => f.2.contains i) = true := by
  intro i hi
  obtain ⟨e, he, hlv⟩ := hl i hi
  exact held_any h.1 he hlv

/-- R3 and R7 together.  A builder run that succeeds from a state that the machine reads
leaves a state that the machine reads, with every recorded store in bounds. -/
theorem build_inv (bufs : Nat → Nat) (S0 : Stack) :
    ∀ (p : Prog) (s : St Val) (st : Stack) (s' : St Val) (ys : List Val),
      Inv bufs S0 s st → build bufs p s = (s', .ok ys) →
      s.next ≤ s'.next ∧ ∃ st', Inv bufs S0 s' st' := by
  intro p
  induction p with
  | yield vs =>
    intro s st s' ys hI h
    simp only [build] at h
    split at h
    · cases h
    · rename_i ys0 hl
      obtain ⟨hs', _⟩ := Prod.mk.inj h
      subst hs'
      exact ⟨Nat.le_refl _, st, inv_useAll hI (uses_held hI (lookups_live hl))⟩
  | op e k ih =>
    intro s st s' ys hI h
    simp only [build] at h
    split at h
    · cases h
    · rename_i hnone
      split at h
      · cases h
      · rename_i v hev
        have hb := eval_bound (s.env.map (·.v)) e v hev
        have hlive : ∀ i ∈ e.uses, ∃ ent, s.env[i]? = some ent ∧
            s.opened.contains ent.scope = true := by
          intro i hi
          obtain ⟨x, hx⟩ := hb i hi
          rw [List.getElem?_map] at hx
          obtain ⟨ent, hent, _⟩ := Option.map_eq_some_iff.1 hx
          exact ⟨ent, hent, liveAll_none hnone i hi ent hent⟩
        have I1 := inv_useAll hI (uses_held hI hlive)
        obtain ⟨st2, I2⟩ := inv_push I1 v
        have := ih _ st2 s' ys I2 h
        exact this
  | sc kd k ih =>
    intro s st s' ys hI h
    simp only [build] at h
    obtain ⟨st2, I2⟩ := inv_push hI (scalarVal kd)
    have := ih _ st2 s' ys I2 h
    exact this
  | store buf w x k ih =>
    intro s st s' ys hI h
    simp only [build] at h
    split at h
    · cases h
    · rename_i v hv
      split at h
      · cases h
      · split at h
        · cases h
        · split at h
          · cases h
          · rename_i range hrange
            have I1 := inv_useAll hI (uses_held hI (is := [x]) (by
              intro i hi
              rw [List.mem_singleton] at hi; subst hi
              exact lookup_live hv))
            have := ih _ st s' ys (inv_writes I1 (storeChk_inb hrange)) h
            exact this
  | ite c thn els k iht ihe ihk =>
    intro s st s' ys hI h
    simp only [build] at h
    split at h
    · cases h
    · rename_i vc hvc
      split at h
      · cases h
      · have I0 := inv_useAll hI (uses_held hI (is := [c]) (by
          intro i hi; rw [List.mem_singleton] at hi; subst hi; exact lookup_live hvc))
        obtain ⟨st0e, Ie⟩ : ∃ st', Inv bufs S0 (s.useAll [c]).enter st' := ⟨_, inv_enter I0⟩
        cases hb1 : build bufs thn (s.useAll [c]).enter with
        | mk s1 r1 =>
          rw [hb1] at h
          cases r1 with
          | error e => simp at h
          | ok y1 =>
            simp only at h
            obtain ⟨hn1, st1, I1⟩ := iht _ _ s1 y1 Ie hb1
            have ho1 : s1.opened = (s.useAll [c]).next :: (s.useAll [c]).opened := by
              have := bracket bufs thn (s.useAll [c]).enter
              rw [hb1] at this
              exact this
            obtain ⟨stL, IL⟩ := inv_leave I0 I1 ho1 hn1
            obtain ⟨st2e, Ie2⟩ : ∃ st', Inv bufs S0 (s1.leave (s.useAll [c])).enter st' :=
              ⟨_, inv_enter IL⟩
            cases hb2 : build bufs els (s1.leave (s.useAll [c])).enter with
            | mk s2 r2 =>
              rw [hb2] at h
              cases r2 with
              | error e => simp at h
              | ok y2 =>
                simp only at h
                obtain ⟨hn2, st3, I3⟩ := ihe _ _ s2 y2 Ie2 hb2
                have ho2 : s2.opened =
                    (s1.leave (s.useAll [c])).next :: (s1.leave (s.useAll [c])).opened := by
                  have := bracket bufs els (s1.leave (s.useAll [c])).enter
                  rw [hb2] at this
                  exact this
                obtain ⟨stM, IM⟩ := inv_leave IL I3 ho2 hn2
                split at h
                · cases h
                · obtain ⟨stF, IF⟩ := inv_foldl y1 IM
                  obtain ⟨hn, hst⟩ := ihk _ stF s' ys IF h
                  rw [foldl_push_next] at hn
                  have e1 : s.next + 1 ≤ s1.next := hn1
                  have e2 : s1.next + 1 ≤ s2.next := hn2
                  have e3 : s2.next ≤ s'.next := hn
                  exact ⟨by omega, hst⟩
  | loop b init body k ihb ihk =>
    intro s st s' ys hI h
    simp only [build] at h
    split at h
    · cases h
    · rename_i cv hcv
      split at h
      · cases h
      · have I0 := inv_useAll hI (uses_held hI (lookups_live hcv))
        obtain ⟨st0e, Ie⟩ : ∃ st', Inv bufs S0 { (s.useAll init).enter with iv := some b } st' :=
          ⟨_, inv_iv (inv_enter I0) b⟩
        obtain ⟨stB, IB⟩ := inv_foldl cv Ie
        cases hb : build bufs body (cv.foldl St.push { (s.useAll init).enter with iv := some b }) with
        | mk s2 r =>
          rw [hb] at h
          cases r with
          | error e => simp at h
          | ok y =>
            simp only at h
            obtain ⟨hn1, st2, I2⟩ := ihb _ _ s2 y IB hb
            have ho : s2.opened = (s.useAll init).next :: (s.useAll init).opened := by
              have := bracket bufs body
                (cv.foldl St.push { (s.useAll init).enter with iv := some b })
              rw [hb, foldl_push_opened] at this
              exact this
            have hn1' : s.next + 1 ≤ s2.next := by
              have h2 := hn1
              rw [foldl_push_next] at h2
              exact h2
            obtain ⟨stL, IL⟩ := inv_leave I0 I2 ho hn1'
            split at h
            · cases h
            · obtain ⟨stF, IF⟩ := inv_foldl cv IL
              obtain ⟨hn, hst⟩ := ihk _ stF s' ys IF h
              rw [foldl_push_next] at hn
              have e3 : s2.next ≤ s'.next := hn
              exact ⟨by omega, hst⟩

/-! ### The kernel as a whole -/

/-- A kernel's start: its operands are values `0..n`, defined in the kernel's own scope. -/
def initial (vs : List Val) : St Val :=
  { env := vs.map fun v => ⟨0, v⟩, opened := [0], next := 1, iv := none, writes := [], tr := [] }

def initialStack (n : Nat) : Stack := [(0, List.range n)]

theorem initial_inv (bufs : Nat → Nat) (vs : List Val) :
    Inv bufs (initialStack vs.length) (initial vs) (initialStack vs.length) := by
  refine ⟨⟨?_, ?_, ?_, ?_, ?_⟩, rfl, ?_⟩
  · rfl
  · intro i e he hl
    have hi : i < vs.length := by
      have : (vs.map fun v => (⟨0, v⟩ : Ent Val))[i]? = some e := he
      rw [List.getElem?_map] at this
      obtain ⟨v, hv, _⟩ := Option.map_eq_some_iff.1 this
      exact (List.getElem?_eq_some_iff.1 hv).1
    refine ⟨List.range vs.length, ?_, List.mem_range.2 hi⟩
    have : e.scope = 0 := by
      have : (vs.map fun v => (⟨0, v⟩ : Ent Val))[i]? = some e := he
      rw [List.getElem?_map] at this
      obtain ⟨v, _, hv⟩ := Option.map_eq_some_iff.1 this
      rw [← hv]
    rw [this]
    exact List.mem_singleton.2 rfl
  · intro t ht
    have : t = 0 := List.mem_singleton.1 ht
    subst this; exact Nat.zero_lt_one
  · intro e he
    obtain ⟨v, _, hv⟩ := List.mem_map.1 he
    rw [← hv]; exact Nat.zero_lt_one
  · exact List.cons_ne_nil _ _
  · intro x hx; cases hx

/-- R3 `no_escape`: whatever a successful build recorded is a well-scoped program.  Every
operand of every operation was defined in the scope of the operation or in an enclosing
one that was still open, every scope opened was closed, and the kernel's own scope is the
only one left. -/
theorem no_escape (bufs : Nat → Nat) (vs : List Val) (p : Prog) (s' : St Val) (ys : List Val)
    (h : build bufs p (initial vs) = (s', .ok ys)) :
    ∃ fr, runEv s'.tr (initialStack vs.length) = some [(0, fr)] := by
  obtain ⟨_, st', hI⟩ := build_inv bufs _ p _ _ s' ys (initial_inv bufs vs) h
  have hb := bracket bufs p (initial vs)
  rw [h] at hb
  have htags := hI.1.tags
  have hop : s'.opened = [0] := hb
  rw [hop] at htags
  cases st' with
  | nil => cases htags
  | cons top rest =>
    obtain ⟨t, fr⟩ := top
    obtain ⟨ht, hr⟩ := List.cons.inj htags
    cases rest with
    | nil => subst ht; exact ⟨fr, hI.2.1⟩
    | cons _ _ => cases hr

/-- R7 `writes_in_bounds`: after a successful build, every store recorded with the bounds of
a static loop is inside its buffer for every iteration of that loop (a store indexed by the
induction variable of a loop with run-time bounds is refused). -/
theorem writes_in_bounds (bufs : Nat → Nat) (vs : List Val) (p : Prog) (s' : St Val)
    (ys : List Val) (h : build bufs p (initial vs) = (s', .ok ys)) :
    InBoundsAll bufs s'.writes := by
  obtain ⟨_, st', hI⟩ := build_inv bufs _ p _ _ s' ys (initial_inv bufs vs) h
  exact hI.2.2

/-! ## The programs the builder must refuse

Each is run on a kernel with an `f32[8, 128]` tile (value 0), a mask scalar (value 1) and a
buffer of 64 rows. -/

def inputs : List Val := [⟨.f32, [8, 128]⟩, ⟨.pred, []⟩]
def rows : Nat → Nat := fun _ => 64

/-- The error a build ends with, if any. -/
def errOf (p : Prog) (vs : List Val := inputs) : Option RErr :=
  match (build rows p (initial vs)).2 with
  | .error e => some e
  | .ok _ => none

def okOf (p : Prog) (vs : List Val := inputs) : Bool :=
  match (build rows p (initial vs)).2 with
  | .error _ => false
  | .ok _ => true

abbrev exp0 : Expr := .un .math (.var 0)

/-- The value of a loop body, stored after the loop. -/
def escapeLoop : Prog :=
  .loop (some (0, 4)) [0] (.op (.un .math (.var 2)) (.yield [3])) (.store 0 ⟨0, 0, 8⟩ 3 (.yield []))

/-- The value of the `then` arm, used in the `else` arm. -/
def escapeArm : Prog :=
  .ite 1 (.op exp0 (.yield [2])) (.op (.un .math (.var 2)) (.yield [3])) (.yield [])

/-- A loop whose body yields an integer for a float carry. -/
def carryKind : Prog :=
  .loop (some (0, 4)) [0] (.op (.cast .s32 (.var 2)) (.yield [3])) (.yield [])

/-- The same with a `bf16` tile: the kind is right, the dtype is not. -/
def carryDType : Prog :=
  .loop (some (0, 4)) [0] (.op (.cast .bf16 (.var 2)) (.yield [3])) (.yield [])

/-- Arms of different kinds. -/
def armsKind : Prog :=
  .ite 1 (.op exp0 (.yield [2])) (.op (.cast .s32 (.var 0)) (.yield [3])) (.yield [])

/-- A mask carried by a loop. -/
def carryMask : Prog := .loop (some (0, 4)) [1] (.yield [2]) (.yield [])

/-- Sixteen rows at a stride of sixteen over `0..5` into 64 rows. -/
def writeOob : Prog :=
  .loop (some (0, 5)) [0] (.store 0 ⟨0, 16, 16⟩ 2 (.yield [2])) (.yield [])

/-- The same over `0..4`: the last window ends exactly at row 64. -/
def writeFits : Prog :=
  .loop (some (0, 4)) [0] (.store 0 ⟨0, 16, 16⟩ 2 (.yield [2])) (.yield [])

/-- A store indexed by a loop that has run-time bounds. -/
def writeDyn : Prog :=
  .loop none [0] (.store 0 ⟨0, 16, 16⟩ 2 (.yield [2])) (.yield [])

/-- A use of a value defined in a region that was never open. -/
def useLater : Prog := .op (.un .math (.var 5)) (.yield [2])

example : errOf escapeLoop = some .escaped := by decide
example : errOf escapeArm = some .escaped := by decide
example : errOf carryKind = some .kindMis := by decide
example : errOf carryDType = some .dtypeMis := by decide
example : errOf armsKind = some .kindMis := by decide
example : errOf carryMask = some .maskCarry := by decide
example : errOf writeOob = some .oob := by decide
example : errOf writeDyn = some .dynBound := by decide
example : okOf writeFits = true := by decide
example : errOf useLater = some (.ty .unbound) := by decide

-- The static judgment rejects the ones a type rules out, and accepts the ones only the
-- builder can tell (dtype, bounds, scope).
def types : List STy := [⟨2, .float⟩, ⟨0, .mask⟩]
example : (chk carryKind types).isNone = true := by decide
example : (chk armsKind types).isNone = true := by decide
example : (chk carryMask types).isNone = true := by decide
example : (chk carryDType types).isSome = true := by decide
example : (chk writeOob types).isSome = true := by decide
example : (chk escapeLoop types).isSome = true := by decide
example : (chk escapeArm types).isSome = true := by decide

/-- Closing a scope only when the body succeeded: the pop that a `?` before it skips. -/
def regionNoRestore (body : Prog) (s : St Val) : St Val × Except RErr (List Val) :=
  match build rows body s.enter with
  | (s1, .ok y) => (s1.leave s, .ok y)
  | (s1, .error e) => (s1, .error e)

/-- And the version that closes it on every path, as the builder does. -/
def regionRestore (body : Prog) (s : St Val) : St Val × Except RErr (List Val) :=
  match build rows body s.enter with
  | (s1, r) => (s1.leave s, r)

example : (regionNoRestore (.yield [9]) (initial inputs)).1.opened ≠ (initial inputs).opened := by
  decide
example : (regionRestore (.yield [9]) (initial inputs)).1.opened = (initial inputs).opened := by
  decide

end KilnRegions

#print axioms KilnRegions.bracket
#print axioms KilnRegions.region_sound
#print axioms KilnRegions.build_inv
#print axioms KilnRegions.no_escape
#print axioms KilnRegions.writes_in_bounds
