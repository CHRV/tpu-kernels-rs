/-! Kinds and static ranks of the typed Kiln frontend.

The frontend (plan M2) types a tile `Tile<D, K>` by a static rank `D` (1 to 4)
and a kind `K` in {Float, Int, UInt, Mask}; the dimensions and the dtype stay run-time
values of the builder (`tpu-kernel`).  This file models

* the static judgment `infer` (what the Rust type checker accepts),
* the builder `eval` (a partial function on `(dtype, dims)` that can fail with
  the error classes of `tpu-kernel`), and
* the cast table, checked against a transcription of `tile_ops.rs::cast`.

and proves that a well-typed term makes the builder fail only with the
*build-time* classes (`Err.build`): never with a kind error or a rank error,
whose checks the types make redundant.  `eval` preserves kind and rank.

NOT checked: the Rust trait impls and macros (this is a model of the rules the
impls must follow; the trybuild snapshots and the byte-identical Mosaic of the M0
prototype check the code), the values computed (only types and shapes), the
memory handles `Vmem<D, K>` / `Hbm<D, K>` / `Smem<D, K>` (their `load` and `store`
return or take a `Tile<D, K>` of the same type by construction, so they add
no rule beyond `var`), `roll` and `concat` (same pattern as `slice`), and the
v5e hardware limits (one class, `targetUnsupported`, kept abstract by
`targetLimit`).

Finding recorded while transcribing the Rust: a cast between `bf16` and `f16`
is `UnsupportedDType` (neither width is larger), so the cast of a Float tile is
total except for that pair (`cast_total`).
-/
set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace KilnTypes

/-! ## Dtypes, kinds, errors -/

inductive DType where
  | f32 | bf16 | f16 | s8 | s16 | s32 | u8 | u16 | u32 | pred
  deriving DecidableEq, Repr

/-- The 10 dtypes of a tile. 64-bit types are in no kind. -/
def DType.all : List DType :=
  [.f32, .bf16, .f16, .s8, .s16, .s32, .u8, .u16, .u32, .pred]

theorem DType.mem_all (d : DType) : d ∈ DType.all := by
  cases d <;> simp [DType.all]

inductive Kind where
  | float | int | uint | mask
  deriving DecidableEq, Repr

def kindOf : DType → Kind
  | .f32 | .bf16 | .f16 => .float
  | .s8 | .s16 | .s32 => .int
  | .u8 | .u16 | .u32 => .uint
  | .pred => .mask

def bits : DType → Nat
  | .f32 | .s32 | .u32 => 32
  | .bf16 | .f16 | .s16 | .u16 => 16
  | .s8 | .u8 => 8
  | .pred => 1

/-- The error classes of the builder. `kindErr` and `rankErr` are the ones the
types rule out; `unbound` is a variable the environment does not define. -/
inductive Err where
  | kindErr | rankErr | unbound
  | dimMismatch | dtypeMismatch | axisRange | bitWidth | maskWidth
  | reduceDType | dotPair | productMismatch | bounds | targetUnsupported | castUnsupported
  deriving DecidableEq, Repr

/-- `BuildErr` of the plan: every class except the two a type rules out. -/
def Err.build : Err → Bool
  | .kindErr | .rankErr | .unbound => false
  | _ => true

/-! ## Static types, run-time values -/

/-- What the Rust type of a tile says: its rank `D` and its kind `K`. -/
structure STy where
  rank : Nat
  kind : Kind
  deriving DecidableEq, Repr

/-- What the builder knows at run time. -/
structure Val where
  dt : DType
  dims : List Nat
  deriving DecidableEq, Repr

/-- A value is described by a static type: same kind, same rank. -/
def Matches (v : Val) (τ : STy) : Prop :=
  kindOf v.dt = τ.kind ∧ v.dims.length = τ.rank

/-- A builder result is acceptable at `τ`: a value of that type, or a build-class error. -/
def Good (r : Except Err Val) (τ : STy) : Prop :=
  match r with
  | .ok v => Matches v τ
  | .error e => e.build = true

def rankOk (n : Nat) : Prop := 1 ≤ n ∧ n ≤ 4

instance (n : Nat) : Decidable (rankOk n) := by unfold rankOk; infer_instance

/-! ## List helpers (own definitions: no dependence on library names) -/

def setAt : List Nat → Nat → Nat → List Nat
  | [], _, _ => []
  | _ :: t, 0, x => x :: t
  | h :: t, n + 1, x => h :: setAt t n x

theorem length_setAt (l : List Nat) (i x : Nat) : (setAt l i x).length = l.length := by
  induction l generalizing i with
  | nil => rfl
  | cons h t ih => cases i <;> simp [setAt, ih]

def dropAt : List Nat → Nat → List Nat
  | [], _ => []
  | _ :: t, 0 => t
  | h :: t, n + 1 => h :: dropAt t n

theorem length_dropAt (l : List Nat) (i : Nat) (h : i < l.length) :
    (dropAt l i).length + 1 = l.length := by
  induction l generalizing i with
  | nil => simp at h
  | cons x t ih =>
    cases i with
    | zero => simp [dropAt]
    | succ n => simp at h; simp [dropAt, ih n (by omega)]

def insAt : List Nat → Nat → Nat → List Nat
  | l, 0, x => x :: l
  | [], _ + 1, x => [x]
  | h :: t, n + 1, x => h :: insAt t n x

theorem length_insAt (l : List Nat) (i x : Nat) (h : i ≤ l.length) :
    (insAt l i x).length = l.length + 1 := by
  induction l generalizing i with
  | nil => cases i <;> simp [insAt] at *
  | cons y t ih => cases i <;> simp at h <;> simp [insAt, ih, *]

def prod (l : List Nat) : Nat := l.foldr (· * ·) 1

/-! ## The cast table -/

inductive CastOp where
  | id | extf | truncf | extsi | extui | trunci | relabel
  | fptosi | fptoui | sitofp | uitofp | maskToTile
  deriving DecidableEq, Repr

/-- A lowering, or the error class (a plain inductive: decidable equality, for `decide`). -/
inductive CRes where
  | ok (c : CastOp)
  | err (e : Err)
  deriving DecidableEq, Repr

def CRes.isOk : CRes → Bool
  | .ok _ => true
  | .err _ => false

def CRes.build : CRes → Bool
  | .ok _ => true
  | .err e => e.build

/-- The cast the frontend lowers, by kind (the plan's table). `to` is never a mask:
there is no target type for one. -/
def castLower (src dst : DType) : CRes :=
  match kindOf src, kindOf dst with
  | _, .mask => .err .kindErr
  | .mask, .float => .err .kindErr
  | .mask, _ => if dst = .s32 ∨ dst = .u32 then .ok .maskToTile else .err .maskWidth
  | .float, .float =>
    if src = dst then .ok .id
    else if bits src < bits dst then .ok .extf
    else if bits dst < bits src then .ok .truncf
    else .err .castUnsupported
  | .float, .int => .ok .fptosi
  | .float, .uint => .ok .fptoui
  | .int, .float => .ok .sitofp
  | .uint, .float => .ok .uitofp
  | sk, _ =>
    if src = dst then .ok .id
    else if bits src < bits dst then (if sk = .uint then .ok .extui else .ok .extsi)
    else if bits dst < bits src then .ok .trunci
    else .ok .relabel

def isFloat (d : DType) : Bool := kindOf d == .float
def isSigned (d : DType) : Bool := kindOf d == .int
def isUnsigned (d : DType) : Bool := kindOf d == .uint
def isInteger (d : DType) : Bool := isSigned d || isUnsigned d

/-- `tpu-kernel/src/tile_ops.rs`, `cast`, line by line, on the arms the order of its
`match` selects (`pred` has no arm but the final one, as in Rust). -/
def castRust (src dst : DType) : CRes :=
  if src = dst then .ok .id
  else if isFloat src ∧ isFloat dst ∧ bits src < bits dst then .ok .extf
  else if isFloat src ∧ isFloat dst ∧ bits dst < bits src then .ok .truncf
  else if isInteger src ∧ isInteger dst ∧ bits src < bits dst then
    (if isUnsigned src then .ok .extui else .ok .extsi)
  else if isInteger src ∧ isInteger dst ∧ bits dst < bits src then .ok .trunci
  else if isInteger src ∧ isInteger dst then .ok .relabel
  else if isFloat src ∧ isSigned dst then .ok .fptosi
  else if isFloat src ∧ isInteger dst then .ok .fptoui
  else if isInteger src ∧ isFloat dst ∧ isSigned src then .ok .sitofp
  else if isInteger src ∧ isFloat dst then .ok .uitofp
  else .err .castUnsupported

/-- T2: on the 9 dtypes of the Rust `cast`, the table is the code. -/
theorem cast_agrees :
    ∀ s ∈ DType.all, ∀ d ∈ DType.all, s ≠ .pred → d ≠ .pred → castRust s d = castLower s d := by
  decide

/-- T1: the cast of a non-mask tile to a non-mask kind always lowers, except the two
`bf16` / `f16` conversions (`UnsupportedDType` in `tpu-kernel`, as in Pallas: the class `castUnsupported`). -/
theorem cast_total :
    ∀ s ∈ DType.all, ∀ d ∈ DType.all, kindOf s ≠ .mask → kindOf d ≠ .mask →
      (castLower s d).isOk = true ∨
        (castLower s d = .err .castUnsupported ∧
          ((s = .bf16 ∧ d = .f16) ∨ (s = .f16 ∧ d = .bf16))) := by
  decide

/-- A mask goes to an integer of 32 bits only (`mask_to_tile`); the other widths are the
build-time class `maskWidth`, a float is a kind error (the type has no such cast). -/
theorem cast_mask :
    ∀ d ∈ DType.all, kindOf d ≠ .mask →
      (kindOf d = .float → castLower .pred d = .err .kindErr) ∧
      (kindOf d ≠ .float →
        (d = .s32 ∨ d = .u32 → castLower .pred d = .ok .maskToTile) ∧
        (¬(d = .s32 ∨ d = .u32) → castLower .pred d = .err .maskWidth)) := by
  decide

/-- What a cast the types accept can fail with. -/
theorem cast_static_build :
    ∀ s ∈ DType.all, ∀ d ∈ DType.all, kindOf d ≠ .mask → ¬(kindOf s = .mask ∧ kindOf d = .float) →
      (castLower s d).build = true := by
  decide

/-! ## Operations -/

inductive UnOp where
  | neg | abs | math | not
  deriving DecidableEq, Repr

/-- `neg`, `abs`: Float and Int; `exp`..`reciprocal` (`math`): Float; `!`: Int, UInt, Mask. -/
def unKinds : UnOp → Kind → Bool
  | .neg, k | .abs, k => k == .float || k == .int
  | .math, k => k == .float
  | .not, k => k != .float

inductive BinOp where
  | add | sub | mul | div | max | min | rem | and | or | xor | shl | shr
  deriving DecidableEq, Repr

def binKinds : BinOp → Kind → Bool
  | .add, k | .sub, k | .mul, k | .div, k | .max, k | .min, k => k != .mask
  | .rem, k | .shl, k | .shr, k => k == .int || k == .uint
  | .and, _ | .or, _ | .xor, _ => true

/-- The v5e limits (8-bit `add`, `mul`; unsigned `max`, `min`): one class, kept abstract. -/
def targetLimit : BinOp → DType → Bool
  | .add, d | .mul, d => d == .s8 || d == .u8
  | .max, d | .min, d => d == .u8 || d == .u16 || d == .u32
  | _, _ => false

/-! ## Scalars

A scalar is known while the kernel is built (`known`) or computed by the device (`dev`, whose
value the term carries only to give the model something to evaluate: the builder never reads
it). The builder folds operations on known scalars in Rust, wrapping like `tpu-kernel`. -/

/-- A scalar's value: its kind (a scalar has one dtype per kind) and its 32 bits. -/
structure SVal where
  k : Kind
  bits : BitVec 32
  deriving DecidableEq

inductive SBin where
  | add | sub | mul | div | rem
  deriving DecidableEq, Repr

def SBin.apply : SBin → BitVec 32 → BitVec 32 → BitVec 32
  | .add, a, b => a + b
  | .sub, a, b => a - b
  | .mul, a, b => a * b
  | .div, a, b => a.sdiv b
  | .rem, a, b => a.srem b

/-- Whether Rust folds `a op b`: a division by zero (or `i32::MIN / -1`) is left to the device. -/
def SBin.foldable : SBin → BitVec 32 → BitVec 32 → Bool
  | .div, a, b | .rem, a, b => b != 0 && !(a == BitVec.intMin 32 && b == -1)
  | _, _, _ => true

inductive SExpr where
  | known (v : BitVec 32)
  | dev (k : Kind) (v : BitVec 32)
  | bin (op : SBin) (a b : SExpr)
  | mo (n : Nat) (a : SExpr)
  deriving DecidableEq

def inferS : SExpr → Option Kind
  | .known _ => some .int
  | .dev k _ => some k
  | .bin _ a b => if inferS a = some .int ∧ inferS b = some .int then some .int else none
  | .mo _ a => if inferS a = some .int then some .int else none

def evalS : SExpr → Except Err SVal
  | .known v => .ok ⟨.int, v⟩
  | .dev k v => .ok ⟨k, v⟩
  | .bin op a b =>
    (evalS a).bind fun va => (evalS b).bind fun vb =>
      if va.k ≠ .int ∨ vb.k ≠ .int then .error .kindErr else .ok ⟨.int, op.apply va.bits vb.bits⟩
  | .mo _ a => (evalS a).bind fun va => if va.k ≠ .int then .error .kindErr else .ok va

/-- What the builder does with scalars: fold what is known. -/
def fold : SExpr → SExpr
  | .bin op a b =>
    match fold a, fold b with
    | .known x, .known y => if op.foldable x y then .known (op.apply x y) else .bin op (.known x) (.known y)
    | a', b' => .bin op a' b'
  | .mo n a => match fold a with
    | .known x => .known x
    | a' => .mo n a'
  | e => e

/-- A scalar the checker accepts evaluates, to a value of its kind. -/
theorem sound_s : ∀ (e : SExpr) (k : Kind), inferS e = some k →
    ∃ v, evalS e = .ok v ∧ v.k = k := by
  intro e
  induction e with
  | known v => intro k h; simp [inferS] at h; subst h; exact ⟨_, rfl, rfl⟩
  | dev k0 v => intro k h; simp [inferS] at h; subst h; exact ⟨_, rfl, rfl⟩
  | bin op a b iha ihb =>
    intro k h
    simp only [inferS] at h; split at h
    · rename_i hc; obtain ⟨ha, hb⟩ := hc; injection h with h; subst h
      obtain ⟨va, hva, hka⟩ := iha _ ha; obtain ⟨vb, hvb, hkb⟩ := ihb _ hb
      refine ⟨⟨.int, op.apply va.bits vb.bits⟩, ?_, rfl⟩
      simp [evalS, hva, hvb, hka, hkb, Except.bind]
    · cases h
  | mo n a iha =>
    intro k h
    simp only [inferS] at h; split at h
    · rename_i hc; injection h with h; subst h
      obtain ⟨va, hva, hka⟩ := iha _ hc
      exact ⟨va, by simp [evalS, hva, hka, Except.bind], hka⟩
    · cases h

/-- Folding known scalars changes nothing the device computes. -/
theorem fold_sound : ∀ e : SExpr, evalS (fold e) = evalS e := by
  intro e
  induction e with
  | known v => rfl
  | dev k v => rfl
  | bin op a b iha ihb =>
    simp only [fold]
    split
    · rename_i x y hx hy
      have ha : evalS a = .ok ⟨.int, x⟩ := by rw [← iha, hx]; rfl
      have hb : evalS b = .ok ⟨.int, y⟩ := by rw [← ihb, hy]; rfl
      split <;> simp [evalS, ha, hb, Except.bind]
    · rename_i a' b' _
      simp only [evalS, iha, ihb]
  | mo n a iha =>
    simp only [fold]
    split
    · rename_i x hx
      have ha : evalS a = .ok ⟨.int, x⟩ := by rw [← iha, hx]; rfl
      simp [evalS, ha, Except.bind]
    · rename_i a' _
      simp only [evalS, iha]

inductive Expr where
  | var (i : Nat)
  | full (dt : DType) (dims : List Nat)
  | iota (dims : List Nat) (axis : Nat)
  | un (op : UnOp) (a : Expr)
  | bin (op : BinOp) (a b : Expr)
  | cmp (a b : Expr)
  | sel (m a b : Expr)
  | dot (a b : Expr)
  | red (axis : Nat) (a : Expr)
  | bcast (dims : List Nat) (a : Expr)
  | sq (axis : Nat) (a : Expr)
  | ex (axis : Nat) (a : Expr)
  | rs (dims : List Nat) (a : Expr)
  | tr (perm : List Nat) (a : Expr)
  | slice (start size : List Nat) (a : Expr)
  | take (axis : Nat) (idx a : Expr)
  | cast (dt : DType) (a : Expr)
  | bitc (dt : DType) (a : Expr)
  | bcastS (s : SExpr) (a : Expr)
  | rollS (s : SExpr) (axis : Nat) (a : Expr)

/-! ## The builder (run-time checks of `tpu-kernel`) -/

def semFull (dt : DType) (dims : List Nat) : Except Err Val := .ok ⟨dt, dims⟩

def semIota (dims : List Nat) (axis : Nat) : Except Err Val :=
  if axis < dims.length then .ok ⟨.s32, dims⟩ else .error .axisRange

def semUn (op : UnOp) (a : Val) : Except Err Val :=
  if unKinds op (kindOf a.dt) then .ok a else .error .kindErr

def semBin (op : BinOp) (a b : Val) : Except Err Val :=
  if binKinds op (kindOf a.dt) = false then .error .kindErr
  else if kindOf b.dt ≠ kindOf a.dt then .error .kindErr
  else if b.dims.length ≠ a.dims.length then .error .rankErr
  else if b.dt ≠ a.dt then .error .dtypeMismatch
  else if b.dims ≠ a.dims then .error .dimMismatch
  else if targetLimit op a.dt then .error .targetUnsupported
  else .ok a

def semCmp (a b : Val) : Except Err Val :=
  if kindOf a.dt = .mask then .error .kindErr
  else if kindOf b.dt ≠ kindOf a.dt then .error .kindErr
  else if b.dims.length ≠ a.dims.length then .error .rankErr
  else if b.dt ≠ a.dt then .error .dtypeMismatch
  else if b.dims ≠ a.dims then .error .dimMismatch
  else .ok ⟨.pred, a.dims⟩

def semSel (m a b : Val) : Except Err Val :=
  if kindOf m.dt ≠ .mask then .error .kindErr
  else if kindOf a.dt = .mask then .error .kindErr
  else if kindOf b.dt ≠ kindOf a.dt then .error .kindErr
  else if m.dims.length ≠ a.dims.length ∨ b.dims.length ≠ a.dims.length then .error .rankErr
  else if b.dt ≠ a.dt then .error .dtypeMismatch
  else if m.dims ≠ a.dims ∨ b.dims ≠ a.dims then .error .dimMismatch
  else .ok a

/-- The MXU pairs: `bf16` / `f32` operands give `f32`, `s8` gives `s32`. -/
def dotOut : DType → DType → Option DType
  | .f32, .f32 | .f32, .bf16 | .bf16, .f32 | .bf16, .bf16 => some .f32
  | .s8, .s8 => some .s32
  | _, _ => none

theorem dotOut_kind : ∀ x ∈ DType.all, ∀ y ∈ DType.all, ∀ o, dotOut x y = some o →
    kindOf o = kindOf x := by
  decide +revert

def semDot (a b : Val) : Except Err Val :=
  match a.dims, b.dims with
  | [m, k], [k', n] =>
    if kindOf b.dt ≠ kindOf a.dt ∨ (kindOf a.dt ≠ .float ∧ kindOf a.dt ≠ .int) then .error .kindErr
    else
      match dotOut a.dt b.dt with
      | none => .error .dotPair
      | some o => if k' = k then .ok ⟨o, [m, n]⟩ else .error .dimMismatch
  | _, _ => .error .rankErr

def semRed (axis : Nat) (a : Val) : Except Err Val :=
  if kindOf a.dt ≠ .float ∧ kindOf a.dt ≠ .int then .error .kindErr
  else if a.dims.length < 2 ∨ 4 < a.dims.length then .error .rankErr
  else if a.dims.length ≤ axis then .error .axisRange
  else if a.dt ≠ .f32 ∧ a.dt ≠ .s32 then .error .reduceDType
  else .ok ⟨a.dt, setAt a.dims axis 1⟩

def semBcast (dims : List Nat) (a : Val) : Except Err Val :=
  if a.dims.length ≠ dims.length then .error .rankErr
  else if ¬((a.dims.zip dims).all fun p => p.1 == p.2 || p.1 == 1) then .error .dimMismatch
  else .ok ⟨a.dt, dims⟩

def semSq (axis : Nat) (a : Val) : Except Err Val :=
  if a.dims.length < 2 ∨ 4 < a.dims.length then .error .rankErr
  else if a.dims.length ≤ axis then .error .axisRange
  else if a.dims[axis]? ≠ some 1 then .error .dimMismatch
  else .ok ⟨a.dt, dropAt a.dims axis⟩

def semEx (axis : Nat) (a : Val) : Except Err Val :=
  if a.dims.length < 1 ∨ 3 < a.dims.length then .error .rankErr
  else if a.dims.length < axis then .error .axisRange
  else .ok ⟨a.dt, insAt a.dims axis 1⟩

def semRs (dims : List Nat) (a : Val) : Except Err Val :=
  if prod a.dims ≠ prod dims then .error .productMismatch else .ok ⟨a.dt, dims⟩

def semTr (perm : List Nat) (a : Val) : Except Err Val :=
  if a.dims.length ≠ perm.length then .error .rankErr
  else if ¬(perm.Nodup ∧ ∀ i ∈ perm, i < perm.length) then .error .axisRange
  else .ok ⟨a.dt, perm.map fun i => a.dims.getD i 1⟩

def semSlice (start size : List Nat) (a : Val) : Except Err Val :=
  if a.dims.length ≠ start.length ∨ a.dims.length ≠ size.length then .error .rankErr
  else if ¬(((start.zip size).zip a.dims).all fun p => p.1.1 + p.1.2 ≤ p.2) then .error .bounds
  else .ok ⟨a.dt, size⟩

def semTake (axis : Nat) (idx a : Val) : Except Err Val :=
  if kindOf idx.dt ≠ .int ∨ kindOf a.dt = .mask then .error .kindErr
  else if idx.dims.length ≠ a.dims.length then .error .rankErr
  else if a.dims.length ≤ axis then .error .axisRange
  else if idx.dt ≠ .s32 then .error .dtypeMismatch
  else if idx.dims ≠ a.dims then .error .dimMismatch
  else .ok a

def semCast (dt : DType) (a : Val) : Except Err Val :=
  match castLower a.dt dt with
  | .ok _ => .ok ⟨dt, a.dims⟩
  | .err e => .error e

def semBitc (dt : DType) (a : Val) : Except Err Val :=
  if kindOf a.dt = .mask ∨ kindOf dt = .mask then .error .kindErr
  else if bits a.dt ≠ bits dt then .error .bitWidth
  else .ok ⟨dt, a.dims⟩

/-- A scalar filling a tile (`broadcast` for `s32`, `broadcast_float` for `f32`). -/
def semBcastS (sv : SVal) (a : Val) : Except Err Val :=
  if kindOf a.dt ≠ sv.k then .error .kindErr
  else if (sv.k = .int ∧ a.dt ≠ .s32) ∨ (sv.k = .float ∧ a.dt ≠ .f32) ∨ sv.k = .uint ∨ sv.k = .mask
  then .error .targetUnsupported
  else .ok a

def semRollS (sv : SVal) (axis : Nat) (a : Val) : Except Err Val :=
  if sv.k ≠ .int ∨ kindOf a.dt = .mask then .error .kindErr
  else if a.dims.length ≤ axis then .error .axisRange
  else .ok a

def eval (env : List Val) : Expr → Except Err Val
  | .var i => match env[i]? with | some v => .ok v | none => .error .unbound
  | .full dt dims => semFull dt dims
  | .iota dims axis => semIota dims axis
  | .un op a => (eval env a).bind (semUn op)
  | .bin op a b => (eval env a).bind fun va => (eval env b).bind (semBin op va)
  | .cmp a b => (eval env a).bind fun va => (eval env b).bind (semCmp va)
  | .sel m a b =>
    (eval env m).bind fun vm => (eval env a).bind fun va => (eval env b).bind (semSel vm va)
  | .dot a b => (eval env a).bind fun va => (eval env b).bind (semDot va)
  | .red axis a => (eval env a).bind (semRed axis)
  | .bcast dims a => (eval env a).bind (semBcast dims)
  | .sq axis a => (eval env a).bind (semSq axis)
  | .ex axis a => (eval env a).bind (semEx axis)
  | .rs dims a => (eval env a).bind (semRs dims)
  | .tr perm a => (eval env a).bind (semTr perm)
  | .slice start size a => (eval env a).bind (semSlice start size)
  | .take axis idx a => (eval env idx).bind fun vi => (eval env a).bind (semTake axis vi)
  | .cast dt a => (eval env a).bind (semCast dt)
  | .bitc dt a => (eval env a).bind (semBitc dt)
  | .bcastS s a => (evalS s).bind fun sv => (eval env a).bind (semBcastS sv)
  | .rollS s axis a => (evalS s).bind fun sv => (eval env a).bind (semRollS sv axis)

/-! ## The static judgment (what the Rust type checker accepts) -/

def inferUn (op : UnOp) (ta : STy) : Option STy :=
  if unKinds op ta.kind = true then some ta else none

def inferBin (op : BinOp) (ta tb : STy) : Option STy :=
  if binKinds op ta.kind = true ∧ tb.kind = ta.kind ∧ tb.rank = ta.rank then some ta else none

def inferCmp (ta tb : STy) : Option STy :=
  if ta.kind ≠ .mask ∧ tb.kind = ta.kind ∧ tb.rank = ta.rank then some ⟨ta.rank, .mask⟩
  else none

def inferSel (tm ta tb : STy) : Option STy :=
  if tm.kind = .mask ∧ ta.kind ≠ .mask ∧ tb.kind = ta.kind ∧ tm.rank = ta.rank ∧
      tb.rank = ta.rank then some ta
  else none

def inferDot (ta tb : STy) : Option STy :=
  if ta.rank = 2 ∧ tb.rank = 2 ∧ tb.kind = ta.kind ∧ (ta.kind = .float ∨ ta.kind = .int)
  then some ta else none

def inferRed (ta : STy) : Option STy :=
  if (ta.kind = .float ∨ ta.kind = .int) ∧ 2 ≤ ta.rank ∧ ta.rank ≤ 4 then some ta else none

def inferBcast (dims : List Nat) (ta : STy) : Option STy :=
  if ta.rank = dims.length then some ta else none

def inferSq (ta : STy) : Option STy :=
  if 2 ≤ ta.rank ∧ ta.rank ≤ 4 then some ⟨ta.rank - 1, ta.kind⟩ else none

def inferEx (ta : STy) : Option STy :=
  if 1 ≤ ta.rank ∧ ta.rank ≤ 3 then some ⟨ta.rank + 1, ta.kind⟩ else none

def inferRs (dims : List Nat) (ta : STy) : Option STy :=
  if rankOk dims.length then some ⟨dims.length, ta.kind⟩ else none

def inferTr (perm : List Nat) (ta : STy) : Option STy :=
  if perm.length = ta.rank then some ta else none

def inferSlice (start size : List Nat) (ta : STy) : Option STy :=
  if start.length = ta.rank ∧ size.length = ta.rank then some ta else none

def inferTake (ti ta : STy) : Option STy :=
  if ti.kind = .int ∧ ti.rank = ta.rank ∧ ta.kind ≠ .mask then some ta else none

def inferCast (dt : DType) (ta : STy) : Option STy :=
  if kindOf dt ≠ .mask ∧ ¬(ta.kind = .mask ∧ kindOf dt = .float) then
    some ⟨ta.rank, kindOf dt⟩
  else none

def inferBitc (dt : DType) (ta : STy) : Option STy :=
  if ta.kind ≠ .mask ∧ kindOf dt ≠ .mask then some ⟨ta.rank, kindOf dt⟩ else none

def inferBcastS (k : Kind) (ta : STy) : Option STy :=
  if (k = .int ∨ k = .float) ∧ ta.kind = k then some ta else none

def inferRollS (k : Kind) (ta : STy) : Option STy :=
  if k = .int ∧ ta.kind ≠ .mask then some ta else none

def infer (Γ : List STy) : Expr → Option STy
  | .var i => Γ[i]?
  | .full dt dims => if kindOf dt ≠ .mask ∧ rankOk dims.length then some ⟨dims.length, kindOf dt⟩ else none
  | .iota dims _ => if rankOk dims.length then some ⟨dims.length, .int⟩ else none
  | .un op a => (infer Γ a).bind (inferUn op)
  | .bin op a b => (infer Γ a).bind fun ta => (infer Γ b).bind (inferBin op ta)
  | .cmp a b => (infer Γ a).bind fun ta => (infer Γ b).bind (inferCmp ta)
  | .sel m a b =>
    (infer Γ m).bind fun tm => (infer Γ a).bind fun ta => (infer Γ b).bind (inferSel tm ta)
  | .dot a b => (infer Γ a).bind fun ta => (infer Γ b).bind (inferDot ta)
  | .red _ a => (infer Γ a).bind inferRed
  | .bcast dims a => (infer Γ a).bind (inferBcast dims)
  | .sq _ a => (infer Γ a).bind inferSq
  | .ex _ a => (infer Γ a).bind inferEx
  | .rs dims a => (infer Γ a).bind (inferRs dims)
  | .tr perm a => (infer Γ a).bind (inferTr perm)
  | .slice start size a => (infer Γ a).bind (inferSlice start size)
  | .take _ idx a => (infer Γ idx).bind fun ti => (infer Γ a).bind (inferTake ti)
  | .cast dt a => (infer Γ a).bind (inferCast dt)
  | .bitc dt a => (infer Γ a).bind (inferBitc dt)
  | .bcastS s a => (inferS s).bind fun k => (infer Γ a).bind (inferBcastS k)
  | .rollS s _ a => (inferS s).bind fun k => (infer Γ a).bind (inferRollS k)

/-! ## Soundness, operation by operation -/

theorem good_error {e : Err} {τ : STy} (h : e.build = true) : Good (.error e) τ := h

theorem good_bind {r : Except Err Val} {f : Val → Except Err Val} {τa τ : STy}
    (hr : Good r τa) (hf : ∀ v, Matches v τa → Good (f v) τ) : Good (r.bind f) τ := by
  cases r with
  | error e => exact hr
  | ok v => exact hf v hr

theorem semUn_good {op ta τ a} (h : inferUn op ta = some τ) (ha : Matches a ta) :
    Good (semUn op a) τ := by
  unfold inferUn at h; split at h
  · injection h with h; subst h; obtain ⟨h1, h2⟩ := ha
    unfold semUn; rw [h1]; simp_all [Good, Matches]
  · cases h

theorem semBin_good {op ta tb τ a b} (h : inferBin op ta tb = some τ)
    (ha : Matches a ta) (hb : Matches b tb) : Good (semBin op a b) τ := by
  unfold inferBin at h; split at h
  · rename_i hc; injection h with h; subst h
    obtain ⟨c1, c2, c3⟩ := hc; obtain ⟨a1, a2⟩ := ha; obtain ⟨b1, b2⟩ := hb
    have k1 : binKinds op (kindOf a.dt) = true := by rw [a1]; exact c1
    have k2 : kindOf b.dt = kindOf a.dt := by rw [a1, b1, c2]
    have k3 : b.dims.length = a.dims.length := by omega
    unfold semBin
    rw [if_neg (by simp [k1]), if_neg (by simp [k2]), if_neg (by simp [k3])]
    by_cases d1 : b.dt = a.dt <;> by_cases d2 : b.dims = a.dims <;>
      by_cases d3 : targetLimit op a.dt = true <;>
      simp [d1, d2, d3, Good, Matches, Err.build, a1, a2]
  · cases h

/-- T5 for the binary operations: when the build-time side conditions hold, the
builder returns the operand (no spurious diagnostic). -/
theorem semBin_progress {op : BinOp} {a b : Val} (hk : binKinds op (kindOf a.dt) = true)
    (hdt : b.dt = a.dt) (hdims : b.dims = a.dims) (hlim : targetLimit op a.dt = false) :
    semBin op a b = .ok a := by
  unfold semBin
  simp [hk, hdt, hdims, hlim]

theorem semCmp_good {ta tb τ a b} (h : inferCmp ta tb = some τ)
    (ha : Matches a ta) (hb : Matches b tb) : Good (semCmp a b) τ := by
  unfold inferCmp at h; split at h
  · rename_i hc; injection h with h; subst h
    obtain ⟨c1, c2, c3⟩ := hc; obtain ⟨a1, a2⟩ := ha; obtain ⟨b1, b2⟩ := hb
    have k1 : kindOf a.dt ≠ .mask := by rw [a1]; exact c1
    have k2 : kindOf b.dt = kindOf a.dt := by rw [a1, b1, c2]
    have k3 : b.dims.length = a.dims.length := by omega
    unfold semCmp
    rw [if_neg k1, if_neg (by simp [k2]), if_neg (by simp [k3])]
    by_cases d1 : b.dt = a.dt <;> by_cases d2 : b.dims = a.dims <;>
      simp [d1, d2, Good, Matches, Err.build, a2, kindOf]
  · cases h

theorem semSel_good {tm ta tb τ m a b} (h : inferSel tm ta tb = some τ)
    (hm : Matches m tm) (ha : Matches a ta) (hb : Matches b tb) : Good (semSel m a b) τ := by
  unfold inferSel at h; split at h
  · rename_i hc; injection h with h; subst h
    obtain ⟨c1, c2, c3, c4, c5⟩ := hc
    obtain ⟨m1, m2⟩ := hm; obtain ⟨a1, a2⟩ := ha; obtain ⟨b1, b2⟩ := hb
    have k1 : kindOf m.dt = .mask := by rw [m1]; exact c1
    have k2 : kindOf a.dt ≠ .mask := by rw [a1]; exact c2
    have k3 : kindOf b.dt = kindOf a.dt := by rw [a1, b1, c3]
    have k4 : m.dims.length = a.dims.length := by omega
    have k5 : b.dims.length = a.dims.length := by omega
    unfold semSel
    rw [if_neg (by simp [k1]), if_neg k2, if_neg (by simp [k3]),
      if_neg (by simp [k4, k5])]
    by_cases d1 : b.dt = a.dt <;> by_cases d2 : m.dims = a.dims <;>
      by_cases d3 : b.dims = a.dims <;> simp_all [Good, Matches, Err.build]
  · cases h

theorem len_two (l : List Nat) (h : l.length = 2) : ∃ m k, l = [m, k] := by
  match l with
  | [m, k] => exact ⟨m, k, rfl⟩
  | [] => simp at h
  | [_] => simp at h
  | _ :: _ :: _ :: _ => simp at h

theorem semDot_good {ta tb τ a b} (h : inferDot ta tb = some τ)
    (ha : Matches a ta) (hb : Matches b tb) : Good (semDot a b) τ := by
  unfold inferDot at h; split at h
  · rename_i hc; injection h with h; subst h
    obtain ⟨c1, c2, c3, c4⟩ := hc; obtain ⟨a1, a2⟩ := ha; obtain ⟨b1, b2⟩ := hb
    obtain ⟨m, k, hda⟩ := len_two _ (a2.trans c1)
    obtain ⟨k', n, hdb⟩ := len_two _ (b2.trans c2)
    have hk : ¬(kindOf b.dt ≠ kindOf a.dt ∨ (kindOf a.dt ≠ .float ∧ kindOf a.dt ≠ .int)) := by
      rw [a1, b1, c3]; rcases c4 with c4 | c4 <;> simp [c4]
    unfold semDot
    rw [hda, hdb]
    simp only []
    rw [if_neg hk]
    cases hd : dotOut a.dt b.dt with
    | none => simp [Good, Err.build]
    | some o =>
      simp only []
      by_cases hkk : k' = k
      · have := dotOut_kind a.dt (DType.mem_all _) b.dt (DType.mem_all _) o hd
        simp [Good, Matches, hkk, this, a1, c1]
      · simp [Good, Err.build, hkk]
  · cases h

theorem semRed_good {axis ta τ a} (h : inferRed ta = some τ) (ha : Matches a ta) :
    Good (semRed axis a) τ := by
  unfold inferRed at h; split at h
  · rename_i hc; injection h with h; subst h
    obtain ⟨c1, c2, c3⟩ := hc; obtain ⟨a1, a2⟩ := ha
    unfold semRed
    have hk : ¬(kindOf a.dt ≠ .float ∧ kindOf a.dt ≠ .int) := by
      rw [a1]; rcases c1 with c | c <;> simp [c]
    rw [if_neg hk, if_neg (by omega)]
    split
    · simp [Good, Err.build]
    · split
      · simp [Good, Err.build]
      · simp [Good, Matches, a1, length_setAt, a2]
  · cases h

theorem semBcast_good {dims ta τ a} (h : inferBcast dims ta = some τ) (ha : Matches a ta) :
    Good (semBcast dims a) τ := by
  unfold inferBcast at h; split at h
  · rename_i hc; injection h with h; subst h
    obtain ⟨a1, a2⟩ := ha
    unfold semBcast
    rw [if_neg (by omega)]
    split
    · simp [Good, Err.build]
    · simp [Good, Matches, a1, hc]
  · cases h

theorem semSq_good {axis ta τ a} (h : inferSq ta = some τ) (ha : Matches a ta) :
    Good (semSq axis a) τ := by
  unfold inferSq at h; split at h
  · rename_i hc; injection h with h; subst h
    obtain ⟨c1, c2⟩ := hc; obtain ⟨a1, a2⟩ := ha
    unfold semSq
    rw [if_neg (by omega)]
    split
    · simp [Good, Err.build]
    · split
      · simp [Good, Err.build]
      · rename_i h1 h2
        have := length_dropAt a.dims axis (by omega)
        simp [Good, Matches, a1]; omega
  · cases h

theorem semEx_good {axis ta τ a} (h : inferEx ta = some τ) (ha : Matches a ta) :
    Good (semEx axis a) τ := by
  unfold inferEx at h; split at h
  · rename_i hc; injection h with h; subst h
    obtain ⟨c1, c2⟩ := hc; obtain ⟨a1, a2⟩ := ha
    unfold semEx
    rw [if_neg (by omega)]
    split
    · simp [Good, Err.build]
    · rename_i h1
      have := length_insAt a.dims axis 1 (by omega)
      simp [Good, Matches, a1]; omega
  · cases h

theorem semRs_good {dims ta τ a} (h : inferRs dims ta = some τ) (ha : Matches a ta) :
    Good (semRs dims a) τ := by
  unfold inferRs at h; split at h
  · injection h with h; subst h
    obtain ⟨a1, a2⟩ := ha
    unfold semRs; split
    · simp [Good, Err.build]
    · simp [Good, Matches, a1]
  · cases h

theorem semTr_good {perm ta τ a} (h : inferTr perm ta = some τ) (ha : Matches a ta) :
    Good (semTr perm a) τ := by
  unfold inferTr at h; split at h
  · rename_i hc; injection h with h; subst h
    obtain ⟨a1, a2⟩ := ha
    unfold semTr
    rw [if_neg (by omega)]
    split
    · simp [Good, Err.build]
    · simp [Good, Matches, a1, hc]
  · cases h

theorem semSlice_good {start size ta τ a} (h : inferSlice start size ta = some τ)
    (ha : Matches a ta) : Good (semSlice start size a) τ := by
  unfold inferSlice at h; split at h
  · rename_i hc; injection h with h; subst h
    obtain ⟨c1, c2⟩ := hc; obtain ⟨a1, a2⟩ := ha
    unfold semSlice
    rw [if_neg (by omega)]
    split
    · simp [Good, Err.build]
    · simp [Good, Matches, a1, c2]
  · cases h

theorem semTake_good {axis ti ta τ i a} (h : inferTake ti ta = some τ)
    (hi : Matches i ti) (ha : Matches a ta) : Good (semTake axis i a) τ := by
  unfold inferTake at h; split at h
  · rename_i hc; injection h with h; subst h
    obtain ⟨c1, c2, c3⟩ := hc; obtain ⟨i1, i2⟩ := hi; obtain ⟨a1, a2⟩ := ha
    unfold semTake
    have hk : ¬(kindOf i.dt ≠ .int ∨ kindOf a.dt = .mask) := by
      rw [i1, a1]; simp [c1, c3]
    rw [if_neg hk, if_neg (by omega)]
    split
    · simp [Good, Err.build]
    · split
      · simp [Good, Err.build]
      · split
        · simp [Good, Err.build]
        · simp [Good, Matches, a1, a2]
  · cases h

theorem semCast_good {dt ta τ a} (h : inferCast dt ta = some τ) (ha : Matches a ta) :
    Good (semCast dt a) τ := by
  unfold inferCast at h; split at h
  · rename_i hc; injection h with h; subst h
    obtain ⟨c1, c2⟩ := hc; obtain ⟨a1, a2⟩ := ha
    unfold semCast
    have hb := cast_static_build a.dt (DType.mem_all _) dt (DType.mem_all _) c1 (by rw [a1]; exact c2)
    cases hc : castLower a.dt dt with
    | ok c => simp [Good, Matches, a2]
    | err e => rw [hc] at hb; simpa [Good, CRes.build] using hb
  · cases h

theorem semBitc_good {dt ta τ a} (h : inferBitc dt ta = some τ) (ha : Matches a ta) :
    Good (semBitc dt a) τ := by
  unfold inferBitc at h; split at h
  · rename_i hc; injection h with h; subst h
    obtain ⟨c1, c2⟩ := hc; obtain ⟨a1, a2⟩ := ha
    unfold semBitc
    have hk : ¬(kindOf a.dt = .mask ∨ kindOf dt = .mask) := by rw [a1]; simp [c1, c2]
    rw [if_neg hk]
    split
    · simp [Good, Err.build]
    · simp [Good, Matches, a2]
  · cases h

theorem semBcastS_good {sv ta τ a} (h : inferBcastS sv.k ta = some τ) (ha : Matches a ta) :
    Good (semBcastS sv a) τ := by
  unfold inferBcastS at h; split at h
  · rename_i hc; injection h with h; subst h
    obtain ⟨c1, c2⟩ := hc; obtain ⟨a1, a2⟩ := ha
    have k1 : kindOf a.dt = sv.k := by rw [a1, c2]
    unfold semBcastS
    rw [if_neg (by simp [k1])]
    split
    · simp [Good, Err.build]
    · simp [Good, Matches, a1, a2]
  · cases h

theorem semRollS_good {sv axis ta τ a} (h : inferRollS sv.k ta = some τ) (ha : Matches a ta) :
    Good (semRollS sv axis a) τ := by
  unfold inferRollS at h; split at h
  · rename_i hc; injection h with h; subst h
    obtain ⟨c1, c2⟩ := hc; obtain ⟨a1, a2⟩ := ha
    have k1 : ¬(sv.k ≠ .int ∨ kindOf a.dt = .mask) := by rw [a1]; simp [c1, c2]
    unfold semRollS
    rw [if_neg k1]
    split
    · simp [Good, Err.build]
    · simp [Good, Matches, a1, a2]
  · cases h

/-! ## The theorems -/

/-- The environment gives each variable a value of its declared type. -/
def EnvOk (Γ : List STy) (env : List Val) : Prop :=
  ∀ (i : Nat) (τ : STy), Γ[i]? = some τ → ∃ v, env[i]? = some v ∧ Matches v τ

/-- Preservation and soundness together: the builder returns a value of the type the
checker inferred, or a build-class error. -/
theorem sound {Γ env} (henv : EnvOk Γ env) :
    ∀ (e : Expr) (τ : STy), infer Γ e = some τ → Good (eval env e) τ := by
  intro e
  induction e with
  | var i =>
    intro τ h
    obtain ⟨v, hv, hm⟩ := henv i τ h
    simp [eval, hv, Good, hm]
  | full dt dims =>
    intro τ h
    simp only [infer] at h; split at h
    · injection h with h; subst h; simp [eval, semFull, Good, Matches]
    · cases h
  | iota dims axis =>
    intro τ h
    simp only [infer] at h; split at h
    · injection h with h; subst h
      simp only [eval, semIota]; split
      · simp [Good, Matches, kindOf]
      · simp [Good, Err.build]
    · cases h
  | un op a iha =>
    intro τ h
    obtain ⟨ta, hta, h⟩ := Option.bind_eq_some_iff.1 h
    exact good_bind (iha ta hta) fun v hv => semUn_good h hv
  | bin op a b iha ihb =>
    intro τ h
    obtain ⟨ta, hta, h⟩ := Option.bind_eq_some_iff.1 h
    obtain ⟨tb, htb, h⟩ := Option.bind_eq_some_iff.1 h
    exact good_bind (iha ta hta) fun va hva =>
      good_bind (ihb tb htb) fun vb hvb => semBin_good h hva hvb
  | cmp a b iha ihb =>
    intro τ h
    obtain ⟨ta, hta, h⟩ := Option.bind_eq_some_iff.1 h
    obtain ⟨tb, htb, h⟩ := Option.bind_eq_some_iff.1 h
    exact good_bind (iha ta hta) fun va hva =>
      good_bind (ihb tb htb) fun vb hvb => semCmp_good h hva hvb
  | sel m a b ihm iha ihb =>
    intro τ h
    obtain ⟨tm, htm, h⟩ := Option.bind_eq_some_iff.1 h
    obtain ⟨ta, hta, h⟩ := Option.bind_eq_some_iff.1 h
    obtain ⟨tb, htb, h⟩ := Option.bind_eq_some_iff.1 h
    exact good_bind (ihm tm htm) fun vm hvm =>
      good_bind (iha ta hta) fun va hva =>
        good_bind (ihb tb htb) fun vb hvb => semSel_good h hvm hva hvb
  | dot a b iha ihb =>
    intro τ h
    obtain ⟨ta, hta, h⟩ := Option.bind_eq_some_iff.1 h
    obtain ⟨tb, htb, h⟩ := Option.bind_eq_some_iff.1 h
    exact good_bind (iha ta hta) fun va hva =>
      good_bind (ihb tb htb) fun vb hvb => semDot_good h hva hvb
  | red axis a iha =>
    intro τ h
    obtain ⟨ta, hta, h⟩ := Option.bind_eq_some_iff.1 h
    exact good_bind (iha ta hta) fun v hv => semRed_good h hv
  | bcast dims a iha =>
    intro τ h
    obtain ⟨ta, hta, h⟩ := Option.bind_eq_some_iff.1 h
    exact good_bind (iha ta hta) fun v hv => semBcast_good h hv
  | sq axis a iha =>
    intro τ h
    obtain ⟨ta, hta, h⟩ := Option.bind_eq_some_iff.1 h
    exact good_bind (iha ta hta) fun v hv => semSq_good h hv
  | ex axis a iha =>
    intro τ h
    obtain ⟨ta, hta, h⟩ := Option.bind_eq_some_iff.1 h
    exact good_bind (iha ta hta) fun v hv => semEx_good h hv
  | rs dims a iha =>
    intro τ h
    obtain ⟨ta, hta, h⟩ := Option.bind_eq_some_iff.1 h
    exact good_bind (iha ta hta) fun v hv => semRs_good h hv
  | tr perm a iha =>
    intro τ h
    obtain ⟨ta, hta, h⟩ := Option.bind_eq_some_iff.1 h
    exact good_bind (iha ta hta) fun v hv => semTr_good h hv
  | slice start size a iha =>
    intro τ h
    obtain ⟨ta, hta, h⟩ := Option.bind_eq_some_iff.1 h
    exact good_bind (iha ta hta) fun v hv => semSlice_good h hv
  | take axis idx a ihi iha =>
    intro τ h
    obtain ⟨ti, hti, h⟩ := Option.bind_eq_some_iff.1 h
    obtain ⟨ta, hta, h⟩ := Option.bind_eq_some_iff.1 h
    exact good_bind (ihi ti hti) fun vi hvi =>
      good_bind (iha ta hta) fun va hva => semTake_good h hvi hva
  | cast dt a iha =>
    intro τ h
    obtain ⟨ta, hta, h⟩ := Option.bind_eq_some_iff.1 h
    exact good_bind (iha ta hta) fun v hv => semCast_good h hv
  | bitc dt a iha =>
    intro τ h
    obtain ⟨ta, hta, h⟩ := Option.bind_eq_some_iff.1 h
    exact good_bind (iha ta hta) fun v hv => semBitc_good h hv
  | bcastS s a iha =>
    intro τ h
    obtain ⟨k, hk, h⟩ := Option.bind_eq_some_iff.1 h
    obtain ⟨ta, hta, h⟩ := Option.bind_eq_some_iff.1 h
    obtain ⟨sv, hsv, hk'⟩ := sound_s s k hk
    subst hk'
    simp only [eval, hsv, Except.bind]
    exact good_bind (iha ta hta) fun v hv => semBcastS_good h hv
  | rollS s axis a iha =>
    intro τ h
    obtain ⟨k, hk, h⟩ := Option.bind_eq_some_iff.1 h
    obtain ⟨ta, hta, h⟩ := Option.bind_eq_some_iff.1 h
    obtain ⟨sv, hsv, hk'⟩ := sound_s s k hk
    subst hk'
    simp only [eval, hsv, Except.bind]
    exact good_bind (iha ta hta) fun v hv => semRollS_good h hv

/-- T3 `static_sound`: a statically well-typed term never makes the builder fail with a
kind error or a rank error (nor with an unbound variable): every failure is a
build-time class. -/
theorem static_sound {Γ env} (henv : EnvOk Γ env) {e : Expr} {τ : STy}
    (h : infer Γ e = some τ) {er : Err} (herr : eval env e = .error er) :
    er.build = true := by
  have := sound henv e τ h
  rw [herr] at this
  exact this

/-- T4 `preservation`: when the builder returns a tile, its dtype has the kind and its
dimensions the rank that the type says. -/
theorem preservation {Γ env} (henv : EnvOk Γ env) {e : Expr} {τ : STy}
    (h : infer Γ e = some τ) {v : Val} (hv : eval env e = .ok v) :
    kindOf v.dt = τ.kind ∧ v.dims.length = τ.rank := by
  have := sound henv e τ h
  rw [hv] at this
  exact this

/-! ## T6, the rank table, and the rejected programs (the trybuild snapshots) -/

abbrev fl2 : STy := ⟨2, .float⟩
abbrev in2 : STy := ⟨2, .int⟩

-- Rank-changing operations.
example : infer [fl2] (.sq 0 (.var 0)) = some ⟨1, .float⟩ := by decide
example : infer [⟨3, .float⟩] (.ex 3 (.var 0)) = some ⟨4, .float⟩ := by decide
example : infer [fl2] (.rs [4, 4, 4] (.var 0)) = some ⟨3, .float⟩ := by decide
example : infer [fl2, fl2] (.dot (.var 0) (.var 1)) = some fl2 := by decide
example : infer [⟨3, .float⟩] (.red 1 (.var 0)) = some ⟨3, .float⟩ := by decide
example : infer [fl2, fl2] (.cmp (.var 0) (.var 1)) = some ⟨2, .mask⟩ := by decide

-- Accepted by the Rust type checker: Mask to Int, Int to Float, same rank.
example : infer [⟨2, .mask⟩] (.cast .s32 (.var 0)) = some in2 := by decide
example : infer [in2] (.cast .f32 (.var 0)) = some fl2 := by decide

-- Rejected (a compile error in Rust).
example : infer [in2] (.un .math (.var 0)) = none := by decide           -- `exp` on Int
example : infer [fl2, fl2] (.sel (.var 0) (.var 0) (.var 1)) = none := by decide -- `select` on a non-mask
example : infer [fl2, in2] (.bin .add (.var 0) (.var 1)) = none := by decide    -- Float + Int
example : infer [⟨1, .float⟩] (.sq 0 (.var 0)) = none := by decide       -- `squeeze` on rank 1
example : infer [⟨2, .mask⟩] (.cast .f32 (.var 0)) = none := by decide   -- Mask to Float
example : infer [fl2] (.cast .pred (.var 0)) = none := by decide         -- no cast to Mask
example : infer [⟨2, .mask⟩, ⟨2, .mask⟩] (.cmp (.var 0) (.var 1)) = none := by decide
example : infer [⟨4, .float⟩] (.ex 0 (.var 0)) = none := by decide       -- rank 5
example : infer [⟨2, .uint⟩, ⟨2, .uint⟩] (.dot (.var 0) (.var 1)) = none := by decide
example : infer [fl2, ⟨3, .float⟩] (.bin .add (.var 0) (.var 1)) = none := by decide -- ranks differ
example : infer [fl2] (.bitc .s32 (.var 0)) = some in2 := by decide

-- A build-time failure the types leave to the builder: reshape to another product.
example : eval [⟨.f32, [8, 128]⟩] (.rs [7, 128] (.var 0)) = .error .productMismatch := rfl
-- A cast of a mask to a 16-bit integer: the table accepts it, `mask_to_tile` refuses the width.
example : eval [⟨.pred, [8, 128]⟩] (.cast .s16 (.var 0)) = .error .maskWidth := rfl

-- Scalars: a known scalar folds, a device one is left; the kinds must match the tile's.
example : infer [fl2] (.bcastS (.dev .float 0) (.var 0)) = some fl2 := by decide
example : infer [in2] (.bcastS (.dev .float 0) (.var 0)) = none := by decide     -- Float scalar, Int tile
example : infer [in2] (.bcastS (.dev .uint 0) (.var 0)) = none := by decide      -- no UInt broadcast
example : infer [in2] (.rollS (.known 3) 0 (.var 0)) = some in2 := by decide
example : infer [in2] (.rollS (.dev .float 0) 0 (.var 0)) = none := by decide
example : eval [⟨.bf16, [8, 128]⟩] (.bcastS (.dev .float 0) (.var 0)) = .error .targetUnsupported := rfl
example : fold (.bin .mul (.known 3) (.known 5)) = .known 15 := by decide
example : fold (.bin .div (.known 3) (.known 0)) = .bin .div (.known 3) (.known 0) := by decide

#print axioms static_sound
#print axioms preservation
#print axioms cast_agrees
#print axioms cast_total
#print axioms sound_s
#print axioms fold_sound

end KilnTypes
