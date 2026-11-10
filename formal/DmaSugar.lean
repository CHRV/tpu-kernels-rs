/-! Typed DMA sugar: `fetch`, `wait()` returning a `Filled` witness, and the tuple wait.

The proposed `tpu-kiln` API adds three forms on top of the present one (a `Dma` token that
borrows its buffer and its semaphore until `Dma::wait`):

* `k_buf.fetch(&src, &mut sem)`: start and wait in one call (`copy_in(..).wait()`);
* `let k = k_buf.copy_in(&src, &mut sem).wait(); k.load()`: `wait` returns a `Filled` witness
  through which the data is read; the witness is not enforced (the buffer can still be read
  without it);
* `(a.copy_in(..), b.copy_in(..)).wait()`: the copies start in tuple order and are waited for in
  tuple order.

This file models the builder as it records a kernel: the present base statements (`BStmt`) with
the checks of `tpu-kiln` (a buffer or a semaphore taken by a DMA is refused, `InFlight`; a token
waited for in another region, `DmaScope`; a dropped token, `Unawaited`) and of `tpu-kernel` (the
count of DMAs in flight must be the same when a region ends as when it began, `DmaCrossesRegion`;
a DMA left at the end of the kernel). Regions (`for_range`, `when`) are recorded once, between
`enter` and `leave`. The sugared statements (`Stmt`) are the proposed forms.

Proved (Lean 4.35.0, no imports, no `sorry`; axioms `propext`, `Quot.sound`, and
`Classical.choice` where the core lemmas `List.mem_erase_of_ne` and `List.length_erase_of_mem`
bring it in):

* refinement (`bfetch_refines`, `step_sim`, `exec_sim`): a sugared program that the builder accepts
  records exactly the operations, in the same order, of its expansion into the present API
  (`desugar`), and ends in the same builder state: the sugar adds no behaviour;
* the guarantees, on every accepted program, sugared or not (`device_safe`, `sugar_device_safe`):
  the trace runs on a device that refuses a read or a write of a buffer while a DMA fills it, a
  second DMA on a semaphore in use, and a wait that matches no DMA in flight; provided the
  semaphore handles name distinct semaphores (`Inj`);
* regions (`wait_in_start_region`, `leave_closes`, `sugar_leave_closes`): a token is waited for
  only in the region that started it, and when a region ends no DMA it started is in flight, even
  a dropped or forgotten one (the count of `tpu-kernel` and the scope check of `tpu-kiln`
  together);
* witnesses (`no_stale_read`): when `Filled` borrows its buffer (Rust then refuses a `&mut` use of
  the buffer while a witness is live), a witness never reads a later fill than its own.

A region is recorded once and the device runs it any number of times; the theorems are about
the recording (and, for the device, one run of each region). That each region leaves the DMAs
in flight as it found them (`leave_closes`) is what makes repeating it safe; the repetitions
themselves are checked in `DmaSugar.tla`.

The pitfalls are concrete traces, run by `decide`: tuple wait in reverse order, dropped result of
`copy_in`, stale witness (an owned witness), witness escaping its region (a loop with no
iteration, an `if` whose arm is not taken), two handles of one semaphore (`DmaSemGrid::at` twice).

NOT checked: the Rust code (this is a model of the rules it must follow); the Rust borrow checker
(modelled by the `borrow` refusal, and non-lexical lifetimes by an explicit `endW` at the last use);
the hardware (the device is the strict one of the memory checker; `DmaSugar.tla` has the counting
semaphore and loops run several times); addresses inside buffers (`TPUMemory.lean`).
-/
set_option linter.unusedSimpArgs false

namespace DmaSugar

/-! ## Maps -/

def upd {α : Type} (f : Nat → α) (x : Nat) (v : α) : Nat → α :=
  fun y => if y = x then v else f y

@[simp] theorem upd_same {α : Type} (f : Nat → α) (x : Nat) (v : α) : upd f x v x = v := by
  simp [upd]

theorem upd_other {α : Type} (f : Nat → α) (x y : Nat) (v : α) (h : y ≠ x) :
    upd f x v y = f y := by
  simp [upd, h]

theorem upd_upd {α : Type} (f : Nat → α) (x : Nat) (v w : α) :
    upd (upd f x v) x w = upd f x w := by
  funext y; by_cases h : y = x <;> simp [upd, h]

theorem upd_self {α : Type} (f : Nat → α) (x : Nat) (v : α) (h : f x = v) : upd f x v = f := by
  funext y; by_cases hy : y = x
  · subst hy; simp [upd, h]
  · simp [upd, hy]

/-! ## Operations recorded, and the device that runs them -/

/-- What the builder records: `tpu.enqueue_dma` into buffer `b` on physical semaphore `p`,
`tpu.wait_dma2`, `vector.load`, `tpu.vector_store`, and the bounds of a region. -/
inductive Op where
  | start (b p : Nat)
  | wait (b p : Nat)
  | read (b : Nat)
  | write (b : Nat)
  | enter
  | leave
  deriving DecidableEq, Repr

/-- The strict device: a buffer is busy while a DMA fills it; a semaphore carries one DMA at a
time (the rule of `tpu-kernel`'s memory checker). `filled` and `garbage` record whether a read
saw data that no DMA or store wrote. -/
structure Dev where
  busy : Nat → Bool
  onSem : Nat → Option Nat
  filled : Nat → Bool
  garbage : Bool

def dev0 : Dev :=
  { busy := fun _ => false, onSem := fun _ => none, filled := fun _ => false, garbage := false }

/-- One operation on the device; `none` is an error (a read in flight, a busy semaphore, a wait
that matches no DMA). -/
def devStep (d : Dev) : Op → Option Dev
  | .start b p =>
      if d.busy b = false ∧ d.onSem p = none then
        some { d with busy := upd d.busy b true, onSem := upd d.onSem p (some b) }
      else none
  | .wait b p =>
      if d.onSem p = some b then
        some { d with busy := upd d.busy b false, onSem := upd d.onSem p none,
                      filled := upd d.filled b true }
      else none
  | .read b => if d.busy b = false then some { d with garbage := d.garbage || !(d.filled b) } else none
  | .write b => if d.busy b = false then some { d with filled := upd d.filled b true } else none
  | .enter => some d
  | .leave => some d

def devRun : Option Dev → List Op → Option Dev
  | d, [] => d
  | none, _ :: _ => none
  | some d, o :: os => devRun (devStep d o) os

theorem devRun_none (os : List Op) : devRun none os = none := by
  cases os <;> rfl

theorem devRun_append (d : Option Dev) (xs ys : List Op) :
    devRun d (xs ++ ys) = devRun (devRun d xs) ys := by
  induction xs generalizing d with
  | nil => rfl
  | cons o os ih =>
    cases d with
    | none => simp [devRun, devRun_none]
    | some d => simp [devRun, ih]

/-- The trace a run takes when every region runs zero times: a loop with no iteration, an `if`
whose arm is not taken. -/
def skipRegions : List Op → Nat → List Op
  | [], _ => []
  | .enter :: os, d => skipRegions os (d + 1)
  | .leave :: os, d => skipRegions os (d - 1)
  | o :: os, 0 => o :: skipRegions os 0
  | _ :: os, d + 1 => skipRegions os (d + 1)

/-! ## The present API (`BStmt`) and the builder -/

/-- A live DMA token: its buffer, its semaphore handle, the region that started it, and a serial
number (ghost: which start it is). -/
structure Tok where
  buf : Nat
  sem : Nat
  scope : Nat
  serial : Nat
  deriving DecidableEq, Repr

/-- An open region: its scope, the count of DMAs in flight when it began (`tpu-kernel`), and the
serials of the DMAs started in it that are still in flight (ghost). -/
structure Frame where
  scope : Nat
  saved : Nat
  pending : List Nat
  deriving DecidableEq, Repr

inductive Err where
  | inFlight | dmaScope | crosses | noValue | borrow | escaped | unawaited | leak
  deriving DecidableEq, Repr

/-- The statements of the present API. -/
inductive BStmt where
  /-- `let t = b.copy_in(&src, &mut h)` -/
  | copyIn (t b h : Nat)
  /-- `t.wait()` -/
  | wait (t : Nat)
  /-- `b.load()` -/
  | load (b : Nat)
  /-- `b.store(..)` -/
  | store (b : Nat)
  /-- the token `t` is dropped without a wait (its `Drop`) -/
  | drop (t : Nat)
  /-- `std::mem::forget(t)`: no `Drop` -/
  | forget (t : Nat)
  /-- a region begins (the body of `for_range`, an arm of `when`), recorded once -/
  | enter
  | leave
  deriving DecidableEq, Repr

/-- The builder: `held` and `semHeld` are the `Option`s of `VmemBuf` and `DmaSem` (taken by a
DMA), `tok` the live tokens, `frames` the open regions, innermost first, the kernel's own last;
`count` is the counter of `tpu-kernel`. `flight` (the buffer each semaphore handle is filling),
`serial` and `dev` (the device run on the trace) are ghosts. -/
@[ext] structure BSt where
  held : Nat → Bool
  semHeld : Nat → Bool
  phys : Nat → Nat
  gen : Nat → Nat
  tok : Nat → Option Tok
  flight : Nat → Option Nat
  frames : List Frame
  next : Nat
  serial : Nat
  count : Nat
  trace : List Op
  dev : Option Dev
  err : Option Err
  late : Option Err

def BSt.init (phys : Nat → Nat) : BSt where
  held := fun _ => true
  semHeld := fun _ => true
  phys := phys
  gen := fun _ => 0
  tok := fun _ => none
  flight := fun _ => none
  frames := [⟨0, 0, []⟩]
  next := 1
  serial := 0
  count := 0
  trace := []
  dev := some dev0
  err := none
  late := none

/-- The innermost open region. -/
def BSt.cur (σ : BSt) : Nat :=
  match σ.frames with
  | f :: _ => f.scope
  | [] => 0

def BSt.emit (σ : BSt) (os : List Op) : BSt :=
  { σ with trace := σ.trace ++ os, dev := devRun σ.dev os }

def fail (σ : BSt) (e : Err) : BSt := { σ with err := some e }

def firstOf (a b : Option Err) : Option Err :=
  match a with
  | some e => some e
  | none => b

def pushHead (s : Nat) : List Frame → List Frame
  | f :: fs => { f with pending := s :: f.pending } :: fs
  | [] => []

def eraseHead (s : Nat) : List Frame → List Frame
  | f :: fs => { f with pending := f.pending.erase s } :: fs
  | [] => []

/-- Starts the copy into `b` on handle `h`; the token `t` holds both. -/
def bstart (σ : BSt) (t b h : Nat) : BSt :=
  BSt.emit
    { σ with held := upd σ.held b false, semHeld := upd σ.semHeld h false,
             tok := upd σ.tok t (some ⟨b, h, σ.cur, σ.serial⟩),
             flight := upd σ.flight h (some b), frames := pushHead σ.serial σ.frames,
             serial := σ.serial + 1, count := σ.count + 1 }
    [.start b (σ.phys h)]

/-- Waits for the copy of token `t` (= `k`); the buffer and the semaphore come back. -/
def bwaitTok (σ : BSt) (t : Nat) (k : Tok) : BSt :=
  BSt.emit
    { σ with held := upd σ.held k.buf true, semHeld := upd σ.semHeld k.sem true,
             gen := upd σ.gen k.buf (σ.gen k.buf + 1), tok := upd σ.tok t none,
             flight := upd σ.flight k.sem none, frames := eraseHead k.serial σ.frames,
             count := σ.count - 1 }
    [.wait k.buf (σ.phys k.sem)]

/-- One statement of the present API, with the checks of `tpu-kiln` and `tpu-kernel`. After
the first refusal nothing more is recorded (the kernel is poisoned). -/
def bstep (σ : BSt) (s : BStmt) : BSt :=
  if σ.err.isSome then σ else
  match s with
  | .copyIn t b h =>
      if σ.tok t ≠ none then fail σ .noValue
      else if σ.held b = true ∧ σ.semHeld h = true then bstart σ t b h
      else fail σ .inFlight
  | .wait t =>
      match σ.tok t with
      | none => fail σ .noValue
      | some k => if k.scope = σ.cur then bwaitTok σ t k else fail σ .dmaScope
  | .load b => if σ.held b = true then σ.emit [.read b] else fail σ .inFlight
  | .store b => if σ.held b = true then σ.emit [.write b] else fail σ .inFlight
  | .drop t =>
      match σ.tok t with
      | none => fail σ .noValue
      | some _ => { σ with tok := upd σ.tok t none, late := firstOf σ.late (some .unawaited) }
  | .forget t =>
      match σ.tok t with
      | none => fail σ .noValue
      | some _ => { σ with tok := upd σ.tok t none }
  | .enter =>
      BSt.emit { σ with frames := ⟨σ.next, σ.count, []⟩ :: σ.frames, next := σ.next + 1 } [.enter]
  | .leave =>
      match σ.frames with
      | f :: g :: rest =>
          if σ.count = f.saved then BSt.emit { σ with frames := g :: rest } [.leave]
          else fail σ .crosses
      | _ => fail σ .noValue

def bexec (σ : BSt) (p : List BStmt) : BSt := p.foldl bstep σ

/-- The result of `tpu_kiln::build`: the first error, else a dropped token (`Unawaited`), else
`tpu-kernel`'s count of DMAs left at the end. -/
def finish (σ : BSt) : Option Err :=
  match σ.err with
  | some e => some e
  | none =>
    match σ.late with
    | some e => some e
    | none => if σ.count = 0 then none else some .leak

/-! ## The proposed sugar (`Stmt`) -/

/-- A `Filled` witness: the buffer, the fill it was made for (`gen` counts the fills of the
buffer waited for so far) and the region of the wait. -/
structure Wit where
  buf : Nat
  gen : Nat
  scope : Nat
  deriving DecidableEq, Repr

/-- `borrowing`: `Filled<'b>` holds the loan of its buffer (taken from the `Dma` token), so Rust
refuses a `&mut` use of the buffer (`copy_in`, `fetch`) while the witness is live. `checkScope`:
`Filled::load` checks that the region of its wait is still open (`check_open`). -/
structure Cfg where
  borrowing : Bool
  checkScope : Bool

/-- The builder with witnesses; `stale` is a ghost: a witness read a later fill than its own. -/
structure St where
  b : BSt
  wit : Nat → Option Wit
  lent : Nat → Bool
  stale : Bool

def St.init (phys : Nat → Nat) : St :=
  { b := BSt.init phys, wit := fun _ => none, lent := fun _ => false, stale := false }

inductive Stmt where
  | base (s : BStmt)
  /-- `b.fetch(&src, &mut h)` -/
  | fetch (b h : Nat)
  /-- `let w = b.fetch(&src, &mut h)` (a `Filled`) -/
  | fetchW (b h w : Nat)
  /-- `let w = t.wait()` -/
  | waitW (t w : Nat)
  /-- `(t1, .., tn).wait()`: waits in tuple order -/
  | waitAll (ts : List Nat)
  /-- `let (w1, .., wn) = (t1, .., tn).wait()` -/
  | waitAllW (tws : List (Nat × Nat))
  /-- `w.load()`, `w` a witness of buffer `b` -/
  | loadW (w b : Nat)
  /-- the last use of `w`: its loan ends (non-lexical lifetimes; `Filled` has no `Drop`) -/
  | endW (w : Nat)

def failS (σ : St) (e : Err) : St := { σ with b := fail σ.b e }

/-- `fetch` as the implementation would write it: no token, one start and one wait. -/
def bfetch (σ : BSt) (b h : Nat) : BSt :=
  if σ.err.isSome then σ else
  if σ.held b = true ∧ σ.semHeld h = true then
    BSt.emit { σ with gen := upd σ.gen b (σ.gen b + 1), serial := σ.serial + 1,
                      flight := upd σ.flight h none }
      [.start b (σ.phys h), .wait b (σ.phys h)]
  else fail σ .inFlight

def mkWit (σ : St) (w buf : Nat) : St :=
  if σ.b.err.isSome then σ else
  match σ.wit w with
  | some _ => failS σ .noValue
  | none => { σ with wit := upd σ.wit w (some ⟨buf, σ.b.gen buf, σ.b.cur⟩),
                     lent := upd σ.lent buf true }

/-- `let w = t.wait()`: the wait, then the witness of the buffer it filled. -/
def waitW1 (σ : St) (t w : Nat) : St :=
  if σ.b.err.isSome then σ else
  match σ.b.tok t with
  | none => failS σ .noValue
  | some k => mkWit { σ with b := bstep σ.b (.wait t) } w k.buf

/-- Whether Rust refuses the statement for a live loan of its buffer. -/
def loanConflict (c : Cfg) (σ : St) : BStmt → Bool
  | .copyIn _ b _ => c.borrowing && σ.lent b
  | _ => false

def step (c : Cfg) (σ : St) (s : Stmt) : St :=
  if σ.b.err.isSome then σ else
  match s with
  | .base s => if loanConflict c σ s then failS σ .borrow else { σ with b := bstep σ.b s }
  | .fetch b h => if c.borrowing && σ.lent b then failS σ .borrow else { σ with b := bfetch σ.b b h }
  | .fetchW b h w =>
      if c.borrowing && σ.lent b then failS σ .borrow
      else mkWit { σ with b := bfetch σ.b b h } w b
  | .waitW t w => waitW1 σ t w
  | .waitAll ts => { σ with b := bexec σ.b (ts.map BStmt.wait) }
  -- The witnesses make no operation: making each as its wait returns, or all after the last
  -- wait, records the same waits in the same order.
  | .waitAllW tws => tws.foldl (fun σ p => waitW1 σ p.1 p.2) σ
  | .loadW w b =>
      match σ.wit w with
      | none => failS σ .noValue
      | some k =>
        if k.buf ≠ b then failS σ .noValue
        else if c.checkScope && !((σ.b.frames.map Frame.scope).contains k.scope) then failS σ .escaped
        else
          { σ with b := bstep σ.b (.load b),
                   stale := σ.stale || ((bstep σ.b (.load b)).err.isNone && k.gen != σ.b.gen b) }
  | .endW w =>
      match σ.wit w with
      | none => failS σ .noValue
      | some k => { σ with wit := upd σ.wit w none, lent := upd σ.lent k.buf false }

def exec (c : Cfg) (σ : St) (p : List Stmt) : St := p.foldl (step c) σ

/-- The temporary token of `fetch`'s expansion (the unnamed `Dma` of `b.copy_in(..).wait()`). -/
def tmp : Nat := 0

/-- The present-API statements a sugared one stands for. -/
def desugar : Stmt → List BStmt
  | .base s => [s]
  | .fetch b h => [.copyIn tmp b h, .wait tmp]
  | .fetchW b h _ => [.copyIn tmp b h, .wait tmp]
  | .waitW t _ => [.wait t]
  | .waitAll ts => ts.map BStmt.wait
  | .waitAllW tws => tws.map (fun p => BStmt.wait p.1)
  | .loadW _ b => [.load b]
  | .endW _ => []

/-! ## Concrete traces (`decide`) -/

/-- Each semaphore handle its own semaphore. -/
def own : Nat → Nat := fun h => h
/-- Every handle the same semaphore: `DmaSemGrid::at([0])` taken twice. -/
def aliased : Nat → Nat := fun _ => 0

def safe : Cfg := { borrowing := true, checkScope := true }
def owned : Cfg := { borrowing := false, checkScope := true }
def unscoped : Cfg := { borrowing := true, checkScope := false }

def run (c : Cfg) (phys : Nat → Nat) (p : List Stmt) : St := exec c (St.init phys) p
def runB (phys : Nat → Nat) (p : List BStmt) : BSt := bexec (BSt.init phys) p

open Stmt BStmt

/-- `k_buf.fetch(&src).load()`: the trace of `copy_in(..).wait()` then `load()`. -/
example : (run safe own [fetchW 1 1 5, loadW 5 1, endW 5]).b.trace =
    [.start 1 1, .wait 1 1, .read 1] := by decide
example : (run safe own [fetchW 1 1 5, loadW 5 1, endW 5]).b.trace =
    (runB own [copyIn 7 1 1, BStmt.wait 7, load 1]).trace := by decide

/-- The tuple wait: starts in tuple order, waits in tuple order (`attention`, `delta`). -/
def pair : List Stmt :=
  [base (copyIn 1 1 1), base (copyIn 2 2 2), waitAllW [(1, 5), (2, 6)], loadW 5 1, loadW 6 2,
   endW 5, endW 6]
example : (run safe own pair).b.trace =
    [.start 1 1, .start 2 2, .wait 1 1, .wait 2 2, .read 1, .read 2] := by decide
example : finish (run safe own pair).b = none ∧ (run safe own pair).b.dev.isSome := by decide

/-! ### Pitfalls -/

/-- Reverse order (what `Drop` at the end of a scope, or two nested closures, would give): a
different trace, so a different Mosaic, though as safe. -/
def reversed : List Stmt :=
  [base (copyIn 1 1 1), base (copyIn 2 2 2), waitAll [2, 1], base (load 1), base (load 2)]
example : (run safe own reversed).b.trace ≠ (run safe own pair).b.trace := by decide
example : finish (run safe own reversed).b = none ∧ (run safe own reversed).b.dev.isSome := by
  decide

/-- The result of `copy_in` dropped: `Unawaited` (`tpu-kiln`); `forget`: the count of
`tpu-kernel` (`leak`); a later use of the buffer: `InFlight`. -/
example : finish (run safe own [base (copyIn 1 1 1), base (drop 1)]).b = some .unawaited := by
  decide
example : finish (run safe own [base (copyIn 1 1 1), base (forget 1)]).b = some .leak := by
  decide
example : (run safe own [base (copyIn 1 1 1), base (drop 1), base (load 1)]).b.err =
    some .inFlight := by decide
/-- `fetch` leaves no token to drop. -/
example : finish (run safe own [fetch 1 1]).b = none := by decide

/-- Stale witness: `w` is kept after its buffer is fetched again. An owned witness reads the
second fill and records the very trace of plain loads; a borrowing one is refused (Rust: the
second `fetch` needs `&mut` while `w` holds the loan). -/
def staleProg : List Stmt := [fetchW 1 1 5, fetch 1 1, loadW 5 1, endW 5]
example : (run owned own staleProg).b.err = none ∧ (run owned own staleProg).stale = true := by
  decide
example : (run owned own staleProg).b.trace =
    (runB own [copyIn 7 1 1, BStmt.wait 7, copyIn 7 1 1, BStmt.wait 7, load 1]).trace := by
  decide
example : (run safe own staleProg).b.err = some .borrow := by decide

/-- A witness made in a region and read after it: refused when `Filled::load` checks its scope;
otherwise accepted, and with zero iterations (or the arm not taken) the read sees no data. -/
def escape : List Stmt := [base enter, fetchW 1 1 5, base leave, loadW 5 1, endW 5]
example : (run safe own escape).b.err = some .escaped := by decide
example : (run unscoped own escape).b.err = none ∧
    ((devRun (some dev0) (skipRegions (run unscoped own escape).b.trace 0)).map Dev.garbage) =
      some true := by decide
/-- `fetch` inside the arm, the witness used inside it: accepted, and no read at all when the arm
is not taken. -/
def inside : List Stmt := [base enter, fetchW 1 1 5, loadW 5 1, endW 5, base leave]
example : (run safe own inside).b.err = none ∧
    ((devRun (some dev0) (skipRegions (run safe own inside).b.trace 0)).map Dev.garbage) =
      some false := by decide
/-- A token started in a region and waited after it: `DmaScope`. -/
example : (run safe own [base enter, base (copyIn 1 1 1), base leave, base (BStmt.wait 1)]).b.err =
    some .crosses := by decide
example : (run safe own [base (copyIn 1 1 1), base enter, base (BStmt.wait 1), base leave]).b.err =
    some .dmaScope := by decide

/-- Two buffers on one semaphore in a tuple wait. With one handle the second start is refused
(Rust: `E0499`, the handle is borrowed by the first token). Two handles of one semaphore
(`DmaSemGrid::at` twice) are accepted, and the strict device refuses the trace. -/
example : (run safe own [base (copyIn 1 1 1), base (copyIn 2 2 1), waitAll [1, 2]]).b.err =
    some .inFlight := by decide
example : (run safe aliased [base (copyIn 1 1 1), base (copyIn 2 2 2), waitAll [1, 2]]).b.err =
    none ∧ (run safe aliased [base (copyIn 1 1 1), base (copyIn 2 2 2), waitAll [1, 2]]).b.dev.isNone := by
  decide

/-! ## The builder: poisoning and the outcome of each statement -/

theorem bstep_poisoned {σ : BSt} (h : σ.err ≠ none) (s : BStmt) : bstep σ s = σ := by
  cases he : σ.err with
  | none => exact absurd he h
  | some e => simp [bstep, he]

theorem bexec_cons (σ : BSt) (s : BStmt) (p : List BStmt) :
    bexec σ (s :: p) = bexec (bstep σ s) p := rfl

theorem bexec_append (σ : BSt) (p q : List BStmt) : bexec σ (p ++ q) = bexec (bexec σ p) q := by
  simp [bexec, List.foldl_append]

theorem bexec_poisoned {σ : BSt} (h : σ.err ≠ none) (p : List BStmt) : bexec σ p = σ := by
  induction p with
  | nil => rfl
  | cons s p ih => rw [bexec_cons, bstep_poisoned h]; exact ih

theorem bstep_ok {σ : BSt} {s : BStmt} (h : (bstep σ s).err = none) : σ.err = none := by
  by_cases hne : σ.err = none
  · exact hne
  · rw [bstep_poisoned hne] at h; exact absurd h hne

theorem bexec_ok_head {σ : BSt} {s : BStmt} {p : List BStmt} (h : (bexec σ (s :: p)).err = none) :
    (bstep σ s).err = none := by
  by_cases hne : (bstep σ s).err = none
  · exact hne
  · rw [bexec_cons, bexec_poisoned hne] at h; exact absurd h hne

theorem bstep_copyIn_ok {σ : BSt} {t b h : Nat} (hok : (bstep σ (.copyIn t b h)).err = none) :
    σ.err = none ∧ σ.tok t = none ∧ σ.held b = true ∧ σ.semHeld h = true ∧
      bstep σ (.copyIn t b h) = bstart σ t b h := by
  have he := bstep_ok hok
  cases ht : σ.tok t with
  | some k => simp [bstep, he, ht, fail] at hok
  | none =>
    by_cases hc : σ.held b = true ∧ σ.semHeld h = true
    · exact ⟨he, rfl, hc.1, hc.2, by simp [bstep, he, ht, hc]⟩
    · exfalso
      have : bstep σ (.copyIn t b h) = fail σ .inFlight := by
        simp only [bstep, he, ht, Option.isSome_none, Bool.false_eq_true, ite_false, ne_eq,
          not_true_eq_false]
        rw [ite_eq_right hc]
      rw [this] at hok; simp [fail] at hok

theorem bstep_wait_ok {σ : BSt} {t : Nat} (hok : (bstep σ (.wait t)).err = none) :
    σ.err = none ∧ ∃ k, σ.tok t = some k ∧ k.scope = σ.cur ∧
      bstep σ (.wait t) = bwaitTok σ t k := by
  have he := bstep_ok hok
  refine ⟨he, ?_⟩
  cases ht : σ.tok t with
  | none => simp [bstep, he, ht, fail] at hok
  | some k =>
    by_cases hs : k.scope = σ.cur
    · exact ⟨k, rfl, hs, by simp [bstep, he, ht, hs]⟩
    · simp [bstep, he, ht, hs, fail] at hok

theorem bstep_load_ok {σ : BSt} {b : Nat} (hok : (bstep σ (.load b)).err = none) :
    σ.err = none ∧ σ.held b = true ∧ bstep σ (.load b) = σ.emit [.read b] := by
  have he := bstep_ok hok
  by_cases hb : σ.held b = true
  · exact ⟨he, hb, by simp [bstep, he, hb]⟩
  · simp [bstep, he, hb, fail] at hok

theorem bstep_store_ok {σ : BSt} {b : Nat} (hok : (bstep σ (.store b)).err = none) :
    σ.err = none ∧ σ.held b = true ∧ bstep σ (.store b) = σ.emit [.write b] := by
  have he := bstep_ok hok
  by_cases hb : σ.held b = true
  · exact ⟨he, hb, by simp [bstep, he, hb]⟩
  · simp [bstep, he, hb, fail] at hok

theorem bstep_drop_ok {σ : BSt} {t : Nat} (hok : (bstep σ (.drop t)).err = none) :
    σ.err = none ∧ (∃ k, σ.tok t = some k) ∧
      bstep σ (.drop t) = { σ with tok := upd σ.tok t none,
                                   late := firstOf σ.late (some .unawaited) } := by
  have he := bstep_ok hok
  cases ht : σ.tok t with
  | none => simp [bstep, he, ht, fail] at hok
  | some k => exact ⟨he, ⟨k, rfl⟩, by simp [bstep, he, ht]⟩

theorem bstep_forget_ok {σ : BSt} {t : Nat} (hok : (bstep σ (.forget t)).err = none) :
    σ.err = none ∧ (∃ k, σ.tok t = some k) ∧
      bstep σ (.forget t) = { σ with tok := upd σ.tok t none } := by
  have he := bstep_ok hok
  cases ht : σ.tok t with
  | none => simp [bstep, he, ht, fail] at hok
  | some k => exact ⟨he, ⟨k, rfl⟩, by simp [bstep, he, ht]⟩

theorem bstep_enter_ok {σ : BSt} (hok : (bstep σ .enter).err = none) :
    σ.err = none ∧ bstep σ .enter =
      BSt.emit { σ with frames := ⟨σ.next, σ.count, []⟩ :: σ.frames, next := σ.next + 1 }
        [.enter] := by
  have he := bstep_ok hok
  exact ⟨he, by simp [bstep, he]⟩

theorem bstep_leave_ok {σ : BSt} (hok : (bstep σ .leave).err = none) :
    σ.err = none ∧ ∃ f g rest, σ.frames = f :: g :: rest ∧ σ.count = f.saved ∧
      bstep σ .leave = BSt.emit { σ with frames := g :: rest } [.leave] := by
  have he := bstep_ok hok
  refine ⟨he, ?_⟩
  match hf : σ.frames with
  | [] => simp [bstep, he, hf, fail] at hok
  | [f] => simp [bstep, he, hf, fail] at hok
  | f :: g :: rest =>
    by_cases hc : σ.count = f.saved
    · exact ⟨f, g, rest, rfl, hc, by simp [bstep, he, hf, hc]⟩
    · simp [bstep, he, hf, hc, fail] at hok

theorem bstep_phys (σ : BSt) (s : BStmt) : (bstep σ s).phys = σ.phys := by
  unfold bstep
  split
  · rfl
  · cases s <;> simp only [] <;> (repeat' split) <;> rfl

/-! ## Refinement: the sugar records what its expansion records -/

theorem eraseHead_pushHead (s : Nat) (fs : List Frame) : eraseHead s (pushHead s fs) = fs := by
  cases fs with
  | nil => rfl
  | cons f fs => simp [pushHead, eraseHead, List.erase_cons_head]

theorem cur_bstart (σ : BSt) (t b h : Nat) : (bstart σ t b h).cur = σ.cur := by
  unfold bstart BSt.emit BSt.cur
  cases hf : σ.frames <;> simp [pushHead, hf]

/-- `fetch` without a token is `copy_in(..).wait()`: same operations, same final state. -/
theorem bfetch_refines (σ : BSt) (b h : Nat) (ht : σ.tok tmp = none) :
    bfetch σ b h = bexec σ [.copyIn tmp b h, .wait tmp] := by
  by_cases he : σ.err = none
  · by_cases hc : σ.held b = true ∧ σ.semHeld h = true
    · have h1 : bstep σ (.copyIn tmp b h) = bstart σ tmp b h := by
        simp [bstep, he, ht, hc]
      have h2 : bstep (bstart σ tmp b h) (.wait tmp) =
          bwaitTok (bstart σ tmp b h) tmp ⟨b, h, σ.cur, σ.serial⟩ := by
        have hcur := cur_bstart σ tmp b h
        have herr : (bstart σ tmp b h).err = none := he
        have htok : (bstart σ tmp b h).tok tmp = some ⟨b, h, σ.cur, σ.serial⟩ := by
          simp [bstart, BSt.emit]
        simp [bstep, herr, htok, hcur]
      rw [bexec_cons, bexec_cons, h1, h2]
      simp only [bexec, List.foldl]
      have hf : bfetch σ b h =
          BSt.emit { σ with gen := upd σ.gen b (σ.gen b + 1), serial := σ.serial + 1,
                            flight := upd σ.flight h none }
            [.start b (σ.phys h), .wait b (σ.phys h)] := by
        simp [bfetch, he, hc]
      rw [hf]
      apply BSt.ext <;> simp [bwaitTok, bstart, BSt.emit, upd_upd]
      · exact (upd_self _ _ _ hc.1).symm
      · exact (upd_self _ _ _ hc.2).symm
      · exact (upd_self _ _ _ ht).symm
      · exact (eraseHead_pushHead _ _).symm
      · rw [← devRun_append]; rfl
    · have h1 : bstep σ (.copyIn tmp b h) = fail σ .inFlight := by
        simp only [bstep, he, ht, Option.isSome_none, Bool.false_eq_true, ite_false, ne_eq,
          not_true_eq_false]
        rw [ite_eq_right hc]
      have hf : bfetch σ b h = fail σ .inFlight := by
        simp only [bfetch, he, Option.isSome_none, Bool.false_eq_true, ite_false]
        rw [ite_eq_right hc]
      rw [bexec_cons, h1, bexec_poisoned (by simp [fail]), hf]
  · rw [bexec_poisoned he]
    simp [bfetch, Option.ne_none_iff_isSome.mp he]

theorem bfetch_tok (σ : BSt) (b h : Nat) : (bfetch σ b h).tok = σ.tok := by
  unfold bfetch
  split
  · rfl
  · split <;> rfl

/-! ### Sugared programs -/

theorem step_poisoned {c : Cfg} {σ : St} (h : σ.b.err ≠ none) (s : Stmt) : step c σ s = σ := by
  cases he : σ.b.err with
  | none => exact absurd he h
  | some e => simp [step, he]

theorem exec_cons (c : Cfg) (σ : St) (s : Stmt) (p : List Stmt) :
    exec c σ (s :: p) = exec c (step c σ s) p := rfl

theorem exec_poisoned {c : Cfg} {σ : St} (h : σ.b.err ≠ none) (p : List Stmt) : exec c σ p = σ := by
  induction p with
  | nil => rfl
  | cons s p ih => rw [exec_cons, step_poisoned h]; exact ih

theorem exec_ok_head {c : Cfg} {σ : St} {s : Stmt} {p : List Stmt}
    (h : (exec c σ (s :: p)).b.err = none) : (step c σ s).b.err = none := by
  by_cases hne : (step c σ s).b.err = none
  · exact hne
  · rw [exec_cons, exec_poisoned hne] at h; exact absurd h hne

theorem mkWit_b (σ : St) (w buf : Nat) (h : (mkWit σ w buf).b.err = none) :
    (mkWit σ w buf).b = σ.b := by
  unfold mkWit at h ⊢
  by_cases he : σ.b.err.isSome = true
  · simp [he]
  · simp only [he] at h ⊢
    cases hw : σ.wit w with
    | none => simp [hw]
    | some k => simp [hw, failS, fail] at h

theorem waitW1_poisoned {σ : St} (h : σ.b.err ≠ none) (t w : Nat) : waitW1 σ t w = σ := by
  cases he : σ.b.err with
  | none => exact absurd he h
  | some e => simp [waitW1, he]

theorem waitW1_b (σ : St) (t w : Nat) (h : (waitW1 σ t w).b.err = none) :
    (waitW1 σ t w).b = bstep σ.b (.wait t) := by
  by_cases he : σ.b.err = none
  · have hs : σ.b.err.isSome = false := by simp [he]
    unfold waitW1 at h ⊢
    simp only [hs] at h ⊢
    cases ht : σ.b.tok t with
    | none => simp [ht, failS, fail] at h
    | some k =>
      simp only [ht, Bool.false_eq_true, ite_false] at h ⊢
      rw [mkWit_b _ _ _ h]
  · rw [waitW1_poisoned he] at h; exact absurd h he

theorem foldW_poisoned {σ : St} (h : σ.b.err ≠ none) (tws : List (Nat × Nat)) :
    tws.foldl (fun σ p => waitW1 σ p.1 p.2) σ = σ := by
  induction tws with
  | nil => rfl
  | cons p rest ih => simp only [List.foldl_cons]; rw [waitW1_poisoned h]; exact ih

theorem foldW_b (tws : List (Nat × Nat)) : ∀ (σ : St),
    (tws.foldl (fun σ p => waitW1 σ p.1 p.2) σ).b.err = none →
    (tws.foldl (fun σ p => waitW1 σ p.1 p.2) σ).b = bexec σ.b (tws.map (fun p => BStmt.wait p.1)) := by
  induction tws with
  | nil => intro σ _; rfl
  | cons p rest ih =>
    intro σ h
    simp only [List.foldl_cons, List.map_cons] at h ⊢
    have h1 : (waitW1 σ p.1 p.2).b.err = none := by
      by_cases hne : (waitW1 σ p.1 p.2).b.err = none
      · exact hne
      · rw [foldW_poisoned hne] at h; exact absurd h hne
    rw [ih _ h, waitW1_b _ _ _ h1, bexec_cons]

/-- A sugared statement the builder accepts ends in the builder state its expansion ends in. -/
theorem step_sim (c : Cfg) (σ : St) (s : Stmt) (ht : σ.b.tok tmp = none)
    (hok : (step c σ s).b.err = none) : (step c σ s).b = bexec σ.b (desugar s) := by
  have he : σ.b.err = none := by
    by_cases hne : σ.b.err = none
    · exact hne
    · rw [step_poisoned hne] at hok; exact absurd hok hne
  have hs : σ.b.err.isSome = false := by simp [he]
  cases s with
  | base s =>
    by_cases hl : loanConflict c σ s = true
    · simp [step, hs, hl, failS, fail] at hok
    · simp [step, hs, hl, desugar, bexec]
  | fetch b h =>
    by_cases hl : (c.borrowing && σ.lent b) = true
    · simp [step, hs, hl, failS, fail] at hok
    · simp only [step, hs, hl, Bool.false_eq_true, ite_false, desugar]
      exact bfetch_refines _ _ _ ht
  | fetchW b h w =>
    by_cases hl : (c.borrowing && σ.lent b) = true
    · simp [step, hs, hl, failS, fail] at hok
    · simp only [step, hs, hl, Bool.false_eq_true, ite_false, desugar] at hok ⊢
      rw [mkWit_b _ _ _ hok]
      exact bfetch_refines _ _ _ ht
  | waitW t w =>
    simp only [step, hs, Bool.false_eq_true, ite_false, desugar] at hok ⊢
    rw [waitW1_b _ _ _ hok]; rfl
  | waitAll ts => simp [step, hs, desugar]
  | waitAllW tws =>
    simp only [step, hs, Bool.false_eq_true, ite_false, desugar] at hok ⊢
    exact foldW_b _ _ hok
  | loadW w b =>
    cases hw : σ.wit w with
    | none => simp [step, hs, hw, failS, fail] at hok
    | some k =>
      by_cases hb : k.buf = b
      · by_cases hc : (c.checkScope && !((σ.b.frames.map Frame.scope).contains k.scope)) = true
        · have hfail : step c σ (.loadW w b) = failS σ .escaped := by
            simp only [step, hs, hw, hb, hc, Bool.false_eq_true, ne_eq, not_true_eq_false,
              ↓reduceIte]
          rw [hfail] at hok; simp [failS, fail] at hok
        · simp only [step, hs, hw, hb, hc, Bool.false_eq_true, ite_false, ne_eq, not_true_eq_false,
            desugar]
          rfl
      · simp [step, hs, hw, hb, failS, fail] at hok
  | endW w =>
    cases hw : σ.wit w with
    | none => simp [step, hs, hw, failS, fail] at hok
    | some k => simp [step, hs, hw, desugar, bexec]

/-- The token names a statement uses. -/
def BStmt.tokens : BStmt → List Nat
  | .copyIn t _ _ => [t]
  | .wait t => [t]
  | .drop t => [t]
  | .forget t => [t]
  | _ => []

def Stmt.tokens : Stmt → List Nat
  | .base s => s.tokens
  | .waitW t _ => [t]
  | .waitAll ts => ts
  | .waitAllW tws => tws.map Prod.fst
  | _ => []

/-- The program leaves the name of `fetch`'s temporary token alone. -/
def NoTmp (p : List Stmt) : Prop := ∀ s ∈ p, tmp ∉ s.tokens

theorem bstep_tok_keep (σ : BSt) (s : BStmt) (hn : tmp ∉ s.tokens) (ht : σ.tok tmp = none) :
    (bstep σ s).tok tmp = none := by
  unfold bstep
  split
  · exact ht
  · cases s with
    | copyIn t b h =>
      have hne : tmp ≠ t := by simpa [BStmt.tokens] using hn
      simp only []
      split
      · exact ht
      · split
        · simp [bstart, BSt.emit, upd_other _ _ _ _ hne, ht]
        · exact ht
    | wait t =>
      have hne : tmp ≠ t := by simpa [BStmt.tokens] using hn
      simp only []
      split
      · exact ht
      · split
        · simp [bwaitTok, BSt.emit, upd_other _ _ _ _ hne, ht]
        · exact ht
    | drop t =>
      have hne : tmp ≠ t := by simpa [BStmt.tokens] using hn
      simp only []
      split
      · exact ht
      · simp [upd_other _ _ _ _ hne, ht]
    | forget t =>
      have hne : tmp ≠ t := by simpa [BStmt.tokens] using hn
      simp only []
      split
      · exact ht
      · simp [upd_other _ _ _ _ hne, ht]
    | load b => simp only []; split <;> first | exact ht | simp [BSt.emit, ht]
    | store b => simp only []; split <;> first | exact ht | simp [BSt.emit, ht]
    | enter => simp [BSt.emit, ht]
    | leave => simp only []; (repeat' split) <;> first | exact ht | simp [BSt.emit, ht]

theorem bexec_tok_keep (q : List BStmt) : ∀ (σ : BSt), (∀ s ∈ q, tmp ∉ s.tokens) →
    σ.tok tmp = none → (bexec σ q).tok tmp = none := by
  induction q with
  | nil => intro σ _ ht; exact ht
  | cons s q ih =>
    intro σ hn ht
    rw [bexec_cons]
    exact ih _ (fun s' hs' => hn s' (by simp [hs'])) (bstep_tok_keep _ _ (hn s (by simp)) ht)

theorem desugar_tok (σ : BSt) (s : Stmt) (hn : tmp ∉ s.tokens) (ht : σ.tok tmp = none) :
    (bexec σ (desugar s)).tok tmp = none := by
  cases s with
  | base s => exact bstep_tok_keep _ _ (by simpa [Stmt.tokens] using hn) ht
  | fetch b h => simp only [desugar]; rw [← bfetch_refines _ _ _ ht, bfetch_tok]; exact ht
  | fetchW b h w => simp only [desugar]; rw [← bfetch_refines _ _ _ ht, bfetch_tok]; exact ht
  | waitW t w =>
    show (bstep σ (.wait t)).tok tmp = none
    exact bstep_tok_keep _ _ (by simpa [Stmt.tokens, BStmt.tokens] using hn) ht
  | waitAll ts =>
    apply bexec_tok_keep _ _ _ ht
    intro s hs
    simp only [desugar, List.mem_map] at hs
    obtain ⟨t, htm, rfl⟩ := hs
    have : t ≠ tmp := fun e => hn (by simp [Stmt.tokens]; exact e ▸ htm)
    simpa [BStmt.tokens] using this.symm
  | waitAllW tws =>
    apply bexec_tok_keep _ _ _ ht
    intro s hs
    simp only [desugar, List.mem_map] at hs
    obtain ⟨p, hpm, rfl⟩ := hs
    have : p.1 ≠ tmp := fun e => hn (by simp [Stmt.tokens]; exact ⟨p.2, e ▸ hpm⟩)
    simpa [BStmt.tokens] using this.symm
  | loadW w b =>
    show (bstep σ (.load b)).tok tmp = none
    exact bstep_tok_keep _ _ (by simp [BStmt.tokens]) ht
  | endW w => exact ht

/-- **Refinement**: a sugared program that the builder accepts ends in the builder state, with the
same trace of operations, as its expansion into the present API. The sugar adds no behaviour;
it can only refuse more (a loan, an escaped witness). -/
theorem exec_sim (c : Cfg) (p : List Stmt) : ∀ (σ : St), NoTmp p → σ.b.tok tmp = none →
    (exec c σ p).b.err = none → (exec c σ p).b = bexec σ.b (p.flatMap desugar) := by
  induction p with
  | nil => intro σ _ _ _; rfl
  | cons s p ih =>
    intro σ hn ht hok
    have h1 : (step c σ s).b.err = none := exec_ok_head hok
    have hs := step_sim c σ s ht h1
    have ht' : (step c σ s).b.tok tmp = none := by
      rw [hs]; exact desugar_tok _ _ (hn s (by simp)) ht
    rw [exec_cons] at hok ⊢
    rw [ih (step c σ s) (fun s' hs' => hn s' (by simp [hs'])) ht' hok, hs, List.flatMap_cons,
      bexec_append]

/-! ## Guarantee 1: the trace is safe on the device -/

/-- Distinct semaphore handles name distinct semaphores. `DmaSemGrid::at` breaks it: each call
gives a new handle, two of them can be the same semaphore. -/
def Inj (f : Nat → Nat) : Prop := ∀ a b, f a = f b → a = b

/-- What the device refuses, read off `devStep`. -/
theorem devStep_read {d : Dev} {b : Nat} (h : devStep d (.read b) ≠ none) : d.busy b = false := by
  by_cases hb : d.busy b = false
  · exact hb
  · simp [devStep, hb] at h
theorem devStep_start {d : Dev} {b p : Nat} (h : devStep d (.start b p) ≠ none) :
    d.busy b = false ∧ d.onSem p = none := by
  by_cases hc : d.busy b = false ∧ d.onSem p = none
  · exact hc
  · simp only [devStep] at h; rw [ite_eq_right hc] at h; exact absurd rfl h
theorem devStep_wait {d : Dev} {b p : Nat} (h : devStep d (.wait b p) ≠ none) :
    d.onSem p = some b := by
  by_cases hc : d.onSem p = some b
  · exact hc
  · simp [devStep, hc] at h

theorem devRun_nil (d : Option Dev) : devRun d [] = d := by cases d <;> rfl

/-- The builder and the device agree: a buffer is busy exactly when a DMA took it, a semaphore
carries the DMA of the handle that took it, and each live token is such a DMA. -/
structure DevInv (σ : BSt) (d : Dev) : Prop where
  dev : σ.dev = some d
  busy : ∀ b, d.busy b = !(σ.held b)
  sem : ∀ h, σ.semHeld h = true ↔ σ.flight h = none
  onSem : ∀ p b, d.onSem p = some b ↔ ∃ h, σ.phys h = p ∧ σ.flight h = some b
  tok : ∀ t k, σ.tok t = some k → σ.flight k.sem = some k.buf
  tokSem : ∀ t t' k k', σ.tok t = some k → σ.tok t' = some k' → k.sem = k'.sem → t = t'

theorem devinv_init (phys : Nat → Nat) : DevInv (BSt.init phys) dev0 where
  dev := rfl
  busy := fun _ => rfl
  sem := fun _ => by simp [BSt.init]
  onSem := fun _ _ => by simp [BSt.init, dev0]
  tok := fun _ _ h => by simp [BSt.init] at h
  tokSem := fun _ _ _ _ h => by simp [BSt.init] at h

theorem devinv_start {σ : BSt} {d : Dev} {t b h : Nat} (hinj : Inj σ.phys) (hi : DevInv σ d)
    (hb : σ.held b = true) (hh : σ.semHeld h = true) :
    DevInv (bstart σ t b h)
      { d with busy := upd d.busy b true, onSem := upd d.onSem (σ.phys h) (some b) } := by
  have hfl : σ.flight h = none := (hi.sem h).1 hh
  have hbusy : d.busy b = false := by rw [hi.busy b, hb]; rfl
  have hfree : d.onSem (σ.phys h) = none := by
    cases hs : d.onSem (σ.phys h) with
    | none => rfl
    | some b' =>
      obtain ⟨h', hp, hf⟩ := (hi.onSem _ _).1 hs
      have := hinj _ _ hp; subst this
      rw [hfl] at hf; cases hf
  have old : ∀ t' k', σ.tok t' = some k' → k'.sem ≠ h := by
    intro t' k' h' hs; have := hi.tok t' k' h'; rw [hs, hfl] at this; cases this
  constructor
  · simp [bstart, BSt.emit, hi.dev, devRun, devStep, hbusy, hfree]
  · intro b'; by_cases e : b' = b
    · subst e; simp [bstart, BSt.emit]
    · simp [bstart, BSt.emit, upd_other _ _ _ _ e, hi.busy b']
  · intro h'; by_cases e : h' = h
    · subst e; simp [bstart, BSt.emit]
    · simp [bstart, BSt.emit, upd_other _ _ _ _ e, hi.sem h']
  · intro p b''
    simp only [bstart, BSt.emit]
    by_cases ep : p = σ.phys h
    · subst ep; simp only [upd_same]
      constructor
      · intro e; cases e; exact ⟨h, rfl, by simp⟩
      · rintro ⟨h', hp, hf⟩
        have := hinj _ _ hp; subst this
        simpa using hf
    · rw [upd_other _ _ _ _ ep, hi.onSem p b'']
      constructor
      · rintro ⟨h', hp, hf⟩
        have hne : h' ≠ h := fun e => ep (by rw [← hp, e])
        exact ⟨h', hp, by rw [upd_other _ _ _ _ hne]; exact hf⟩
      · rintro ⟨h', hp, hf⟩
        have hne : h' ≠ h := fun e => ep (by rw [← hp, e])
        exact ⟨h', hp, by rwa [upd_other _ _ _ _ hne] at hf⟩
  · intro t' k' ht'
    simp only [bstart, BSt.emit] at ht' ⊢
    by_cases e : t' = t
    · subst e; simp at ht'; subst ht'; simp
    · rw [upd_other _ _ _ _ e] at ht'
      rw [upd_other _ _ _ _ (old t' k' ht')]; exact hi.tok t' k' ht'
  · intro t1 t2 k1 k2 h1 h2 hs
    simp only [bstart, BSt.emit] at h1 h2
    by_cases e1 : t1 = t
    · by_cases e2 : t2 = t
      · rw [e1, e2]
      · subst e1; simp at h1; subst h1
        rw [upd_other _ _ _ _ e2] at h2
        exact absurd hs.symm (old t2 k2 h2)
    · rw [upd_other _ _ _ _ e1] at h1
      by_cases e2 : t2 = t
      · subst e2; simp at h2; subst h2
        exact absurd hs (old t1 k1 h1)
      · rw [upd_other _ _ _ _ e2] at h2
        exact hi.tokSem _ _ _ _ h1 h2 hs

theorem devinv_wait {σ : BSt} {d : Dev} {t : Nat} {k : Tok} (hinj : Inj σ.phys) (hi : DevInv σ d)
    (ht : σ.tok t = some k) :
    DevInv (bwaitTok σ t k)
      { d with busy := upd d.busy k.buf false, onSem := upd d.onSem (σ.phys k.sem) none,
               filled := upd d.filled k.buf true } := by
  have hfl := hi.tok t k ht
  have hon : d.onSem (σ.phys k.sem) = some k.buf := (hi.onSem _ _).2 ⟨k.sem, rfl, hfl⟩
  constructor
  · simp [bwaitTok, BSt.emit, hi.dev, devRun, devStep, hon]
  · intro b'; by_cases e : b' = k.buf
    · subst e; simp [bwaitTok, BSt.emit]
    · simp [bwaitTok, BSt.emit, upd_other _ _ _ _ e, hi.busy b']
  · intro h'; by_cases e : h' = k.sem
    · subst e; simp [bwaitTok, BSt.emit]
    · simp [bwaitTok, BSt.emit, upd_other _ _ _ _ e, hi.sem h']
  · intro p b''
    simp only [bwaitTok, BSt.emit]
    by_cases ep : p = σ.phys k.sem
    · subst ep; simp only [upd_same]
      constructor
      · intro e; cases e
      · rintro ⟨h', hp, hf⟩
        have := hinj _ _ hp; subst this
        simp at hf
    · rw [upd_other _ _ _ _ ep, hi.onSem p b'']
      constructor
      · rintro ⟨h', hp, hf⟩
        have hne : h' ≠ k.sem := fun e => ep (by rw [← hp, e])
        exact ⟨h', hp, by rw [upd_other _ _ _ _ hne]; exact hf⟩
      · rintro ⟨h', hp, hf⟩
        have hne : h' ≠ k.sem := fun e => ep (by rw [← hp, e])
        exact ⟨h', hp, by rwa [upd_other _ _ _ _ hne] at hf⟩
  · intro t' k' ht'
    simp only [bwaitTok, BSt.emit] at ht' ⊢
    by_cases e : t' = t
    · subst e; simp at ht'
    · rw [upd_other _ _ _ _ e] at ht'
      have hs : k'.sem ≠ k.sem := fun hs => e (hi.tokSem t' t k' k ht' ht hs)
      rw [upd_other _ _ _ _ hs]; exact hi.tok t' k' ht'
  · intro t1 t2 k1 k2 h1 h2 hs
    simp only [bwaitTok, BSt.emit] at h1 h2
    by_cases e1 : t1 = t
    · subst e1; simp at h1
    · by_cases e2 : t2 = t
      · subst e2; simp at h2
      · rw [upd_other _ _ _ _ e1] at h1; rw [upd_other _ _ _ _ e2] at h2
        exact hi.tokSem _ _ _ _ h1 h2 hs

theorem devinv_untok {σ : BSt} {d : Dev} {t : Nat} (hi : DevInv σ d) (l : Option Err) :
    DevInv { σ with tok := upd σ.tok t none, late := l } d where
  dev := hi.dev
  busy := hi.busy
  sem := hi.sem
  onSem := hi.onSem
  tok := fun t' k' h' => by
    change upd σ.tok t none t' = some k' at h'
    by_cases e : t' = t
    · subst e; simp at h'
    · rw [upd_other _ _ _ _ e] at h'; exact hi.tok t' k' h'
  tokSem := fun t1 t2 k1 k2 h1 h2 hs => by
    change upd σ.tok t none t1 = some k1 at h1
    change upd σ.tok t none t2 = some k2 at h2
    by_cases e1 : t1 = t
    · subst e1; simp at h1
    · by_cases e2 : t2 = t
      · subst e2; simp at h2
      · rw [upd_other _ _ _ _ e1] at h1; rw [upd_other _ _ _ _ e2] at h2
        exact hi.tokSem _ _ _ _ h1 h2 hs

theorem devinv_bstep {σ : BSt} {d : Dev} (hinj : Inj σ.phys) (hi : DevInv σ d) (s : BStmt)
    (hok : (bstep σ s).err = none) : ∃ d', DevInv (bstep σ s) d' := by
  cases s with
  | copyIn t b h =>
    obtain ⟨_, _, hb, hh, he⟩ := bstep_copyIn_ok hok
    rw [he]; exact ⟨_, devinv_start hinj hi hb hh⟩
  | wait t =>
    obtain ⟨_, k, ht, _, he⟩ := bstep_wait_ok hok
    rw [he]; exact ⟨_, devinv_wait hinj hi ht⟩
  | load b =>
    obtain ⟨_, hb, he⟩ := bstep_load_ok hok
    have hbusy : d.busy b = false := by rw [hi.busy b, hb]; rfl
    rw [he]
    exact ⟨{ d with garbage := d.garbage || !(d.filled b) },
      { dev := by simp [BSt.emit, hi.dev, devRun, devStep, hbusy],
        busy := hi.busy, sem := hi.sem, onSem := hi.onSem, tok := hi.tok, tokSem := hi.tokSem }⟩
  | store b =>
    obtain ⟨_, hb, he⟩ := bstep_store_ok hok
    have hbusy : d.busy b = false := by rw [hi.busy b, hb]; rfl
    rw [he]
    exact ⟨{ d with filled := upd d.filled b true },
      { dev := by simp [BSt.emit, hi.dev, devRun, devStep, hbusy],
        busy := hi.busy, sem := hi.sem, onSem := hi.onSem, tok := hi.tok, tokSem := hi.tokSem }⟩
  | drop t =>
    obtain ⟨_, _, he⟩ := bstep_drop_ok hok
    rw [he]; exact ⟨d, devinv_untok hi _⟩
  | forget t =>
    obtain ⟨_, _, he⟩ := bstep_forget_ok hok
    rw [he]; exact ⟨d, devinv_untok hi σ.late⟩
  | enter =>
    obtain ⟨_, he⟩ := bstep_enter_ok hok
    rw [he]
    exact ⟨d, { dev := by simp [BSt.emit, hi.dev, devRun, devStep], busy := hi.busy,
                sem := hi.sem, onSem := hi.onSem, tok := hi.tok, tokSem := hi.tokSem }⟩
  | leave =>
    obtain ⟨_, f, g, rest, _, _, he⟩ := bstep_leave_ok hok
    rw [he]
    exact ⟨d, { dev := by simp [BSt.emit, hi.dev, devRun, devStep], busy := hi.busy,
                sem := hi.sem, onSem := hi.onSem, tok := hi.tok, tokSem := hi.tokSem }⟩

theorem devinv_bexec (p : List BStmt) : ∀ (σ : BSt) (d : Dev), Inj σ.phys → DevInv σ d →
    (bexec σ p).err = none → ∃ d', DevInv (bexec σ p) d' := by
  induction p with
  | nil => intro σ d _ hi _; exact ⟨d, hi⟩
  | cons s p ih =>
    intro σ d hinj hi hok
    obtain ⟨d1, hi1⟩ := devinv_bstep hinj hi s (bexec_ok_head hok)
    rw [bexec_cons] at hok ⊢
    exact ih _ d1 (by rw [bstep_phys]; exact hinj) hi1 hok

/-- Each statement appends operations to the trace and runs them on the ghost device. -/
theorem bstep_ops (σ : BSt) (s : BStmt) :
    ∃ os, (bstep σ s).trace = σ.trace ++ os ∧ (bstep σ s).dev = devRun σ.dev os := by
  unfold bstep
  split
  · exact ⟨[], by simp, by simp [devRun_nil]⟩
  · cases s <;> simp only [] <;> (repeat' split) <;> first
      | exact ⟨_, rfl, rfl⟩
      | (refine ⟨[], ?_, ?_⟩ <;> simp [fail, devRun_nil])

theorem dev_of_trace (p : List BStmt) : ∀ σ : BSt, σ.dev = devRun (some dev0) σ.trace →
    (bexec σ p).dev = devRun (some dev0) (bexec σ p).trace := by
  induction p with
  | nil => intro σ h; exact h
  | cons s p ih =>
    intro σ h; rw [bexec_cons]; apply ih
    obtain ⟨os, ht, hd⟩ := bstep_ops σ s
    rw [ht, hd, h, devRun_append]

/-- **Device safety** of the present API: when the semaphore handles name distinct semaphores,
the trace of every program the builder accepts runs on the strict device. No read or write of a
buffer while a DMA fills it (`devStep_read`), no DMA on a semaphore in use (`devStep_start`), no
wait that matches no DMA in flight (`devStep_wait`). -/
theorem device_safe (phys : Nat → Nat) (hinj : Inj phys) (p : List BStmt)
    (hok : (runB phys p).err = none) : devRun (some dev0) (runB phys p).trace ≠ none := by
  obtain ⟨d, hi⟩ := devinv_bexec p _ _ hinj (devinv_init phys) hok
  have h := dev_of_trace p (BSt.init phys) (by simp [BSt.init, devRun_nil])
  unfold runB
  rw [← h, hi.dev]; simp

/-- ... and so is the trace of every sugared program the builder accepts. -/
theorem sugar_device_safe (c : Cfg) (phys : Nat → Nat) (hinj : Inj phys) (p : List Stmt)
    (hn : NoTmp p) (hok : (run c phys p).b.err = none) :
    devRun (some dev0) (run c phys p).b.trace ≠ none := by
  have hs := exec_sim c p (St.init phys) hn rfl hok
  unfold run at hok ⊢
  rw [hs] at hok ⊢
  exact device_safe phys hinj _ hok

/-! ## Guarantee 2: regions -/

/-- The counter of `tpu-kernel` against the regions: in each open region, the DMAs in flight are
those counted when it began plus those it started (`pending`); the kernel's region began at 0. -/
def Chain : Nat → List Frame → Prop
  | _, [] => False
  | c, [f] => c = f.saved + f.pending.length ∧ f.saved = 0
  | c, f :: g :: rest => c = f.saved + f.pending.length ∧ Chain f.saved (g :: rest)

/-- Inner regions have larger scope numbers (they are fresh). -/
def Desc : List Frame → Prop
  | [] => True
  | f :: rest => (∀ g ∈ rest, g.scope < f.scope) ∧ Desc rest

structure RegInv (σ : BSt) : Prop where
  chain : Chain σ.count σ.frames
  desc : Desc σ.frames
  below : ∀ f ∈ σ.frames, f.scope < σ.next
  tokBelow : ∀ t k, σ.tok t = some k → k.scope < σ.next
  tokIn : ∀ t k, σ.tok t = some k → ∀ f ∈ σ.frames, f.scope = k.scope → k.serial ∈ f.pending
  serialInj : ∀ t t' k k', σ.tok t = some k → σ.tok t' = some k' → k.serial = k'.serial → t = t'
  serialBelow : ∀ t k, σ.tok t = some k → k.serial < σ.serial

theorem chain_fst {c : Nat} {f : Frame} {fs : List Frame} (h : Chain c (f :: fs)) :
    c = f.saved + f.pending.length := by
  cases fs with
  | nil => exact h.1
  | cons g rest => exact h.1

theorem chain_head {c c' : Nat} {f f' : Frame} {fs : List Frame} (h : Chain c (f :: fs))
    (hs : f'.saved = f.saved) (hc : c' = f'.saved + f'.pending.length) : Chain c' (f' :: fs) := by
  cases fs with
  | nil => exact ⟨hc, by rw [hs]; exact h.2⟩
  | cons g rest => exact ⟨hc, by rw [hs]; exact h.2⟩

theorem frames_cons {σ : BSt} (hi : RegInv σ) : ∃ f fs, σ.frames = f :: fs := by
  cases hf : σ.frames with
  | nil => have := hi.chain; rw [hf] at this; exact absurd this (by simp [Chain])
  | cons f fs => exact ⟨f, fs, rfl⟩

theorem reginv_init (phys : Nat → Nat) : RegInv (BSt.init phys) where
  chain := by simp [BSt.init, Chain]
  desc := by simp [BSt.init, Desc]
  below := by simp [BSt.init]
  tokBelow := by simp [BSt.init]
  tokIn := by simp [BSt.init]
  serialInj := by simp [BSt.init]
  serialBelow := by simp [BSt.init]

theorem reginv_start {σ : BSt} {t b h : Nat} (hi : RegInv σ) (ht : σ.tok t = none) :
    RegInv (bstart σ t b h) := by
  obtain ⟨f, fs, hfr⟩ := frames_cons hi
  have hcur : σ.cur = f.scope := by simp [BSt.cur, hfr]
  have hdesc := hi.desc; rw [hfr] at hdesc
  have hch := hi.chain; rw [hfr] at hch
  have hfb : f.scope < σ.next := hi.below f (by simp [hfr])
  have hfr' : (bstart σ t b h).frames = { f with pending := σ.serial :: f.pending } :: fs := by
    simp [bstart, BSt.emit, pushHead, hfr]
  have htok : ∀ t' k', (bstart σ t b h).tok t' = some k' →
      (t' = t ∧ k' = ⟨b, h, σ.cur, σ.serial⟩) ∨ (t' ≠ t ∧ σ.tok t' = some k') := by
    intro t' k' h'
    simp only [bstart, BSt.emit] at h'
    by_cases e : t' = t
    · subst e; simp at h'; exact Or.inl ⟨rfl, h'.symm⟩
    · rw [upd_other _ _ _ _ e] at h'; exact Or.inr ⟨e, h'⟩
  constructor
  · rw [hfr']
    exact chain_head hch rfl (by simp [bstart, BSt.emit]; have := chain_fst hch; omega)
  · rw [hfr']; exact hdesc
  · rw [hfr']; intro g hg
    simp only [List.mem_cons] at hg
    rcases hg with rfl | hg
    · exact hfb
    · exact hi.below g (by simp [hfr, hg])
  · intro t' k' h'
    rcases htok t' k' h' with ⟨_, rfl⟩ | ⟨_, h'⟩
    · show σ.cur < σ.next; rw [hcur]; exact hfb
    · exact hi.tokBelow t' k' h'
  · intro t' k' h' g hg hs
    rw [hfr'] at hg
    simp only [List.mem_cons] at hg
    rcases htok t' k' h' with ⟨_, rfl⟩ | ⟨_, h'⟩
    · rcases hg with rfl | hg
      · simp
      · have := hdesc.1 g hg; simp only [hcur] at hs; omega
    · rcases hg with rfl | hg
      · have := hi.tokIn t' k' h' f (by simp [hfr]) hs
        simp [this]
      · exact hi.tokIn t' k' h' g (by simp [hfr, hg]) hs
  · intro t1 t2 k1 k2 h1 h2 hs
    rcases htok t1 k1 h1 with ⟨e1, rfl⟩ | ⟨e1, h1⟩ <;>
      rcases htok t2 k2 h2 with ⟨e2, rfl⟩ | ⟨e2, h2⟩
    · rw [e1, e2]
    · have := hi.serialBelow t2 k2 h2; simp at hs; omega
    · have := hi.serialBelow t1 k1 h1; simp at hs; omega
    · exact hi.serialInj _ _ _ _ h1 h2 hs
  · intro t' k' h'
    rcases htok t' k' h' with ⟨_, rfl⟩ | ⟨_, h'⟩
    · simp [bstart, BSt.emit]
    · have := hi.serialBelow t' k' h'; simp [bstart, BSt.emit]; omega

theorem reginv_wait {σ : BSt} {t : Nat} {k : Tok} (hi : RegInv σ) (ht : σ.tok t = some k)
    (hs : k.scope = σ.cur) : RegInv (bwaitTok σ t k) := by
  obtain ⟨f, fs, hfr⟩ := frames_cons hi
  have hcur : σ.cur = f.scope := by simp [BSt.cur, hfr]
  have hdesc := hi.desc; rw [hfr] at hdesc
  have hch := hi.chain; rw [hfr] at hch
  have hmem : k.serial ∈ f.pending := hi.tokIn t k ht f (by simp [hfr]) (by rw [hs, hcur])
  have hlen := List.length_erase_of_mem hmem
  have hpos : 0 < f.pending.length := List.length_pos_of_mem hmem
  have hfr' : (bwaitTok σ t k).frames =
      { f with pending := f.pending.erase k.serial } :: fs := by
    simp [bwaitTok, BSt.emit, eraseHead, hfr]
  have htok : ∀ t' k', (bwaitTok σ t k).tok t' = some k' → t' ≠ t ∧ σ.tok t' = some k' := by
    intro t' k' h'
    simp only [bwaitTok, BSt.emit] at h'
    by_cases e : t' = t
    · subst e; simp at h'
    · rw [upd_other _ _ _ _ e] at h'; exact ⟨e, h'⟩
  constructor
  · rw [hfr']
    exact chain_head hch rfl (by simp [bwaitTok, BSt.emit, hlen]; have := chain_fst hch; omega)
  · rw [hfr']; exact hdesc
  · rw [hfr']; intro g hg
    simp only [List.mem_cons] at hg
    rcases hg with rfl | hg
    · exact hi.below f (by simp [hfr])
    · exact hi.below g (by simp [hfr, hg])
  · intro t' k' h'; exact hi.tokBelow t' k' (htok t' k' h').2
  · intro t' k' h' g hg hsc
    obtain ⟨e, h'⟩ := htok t' k' h'
    rw [hfr'] at hg
    simp only [List.mem_cons] at hg
    rcases hg with rfl | hg
    · have hm := hi.tokIn t' k' h' f (by simp [hfr]) hsc
      have hne : k'.serial ≠ k.serial := fun e' => e (hi.serialInj _ _ _ _ h' ht e')
      exact (List.mem_erase_of_ne hne).2 hm
    · exact hi.tokIn t' k' h' g (by simp [hfr, hg]) hsc
  · intro t1 t2 k1 k2 h1 h2 hsr
    exact hi.serialInj _ _ _ _ (htok t1 k1 h1).2 (htok t2 k2 h2).2 hsr
  · intro t' k' h'; exact hi.serialBelow t' k' (htok t' k' h').2

theorem reginv_untok {σ : BSt} {t : Nat} (hi : RegInv σ) (l : Option Err) :
    RegInv { σ with tok := upd σ.tok t none, late := l } := by
  have htok : ∀ t' k', upd σ.tok t none t' = some k' → σ.tok t' = some k' := by
    intro t' k' h'
    by_cases e : t' = t
    · subst e; simp at h'
    · rwa [upd_other _ _ _ _ e] at h'
  exact { chain := hi.chain, desc := hi.desc, below := hi.below,
          tokBelow := fun t' k' h' => hi.tokBelow t' k' (htok t' k' h'),
          tokIn := fun t' k' h' => hi.tokIn t' k' (htok t' k' h'),
          serialInj := fun t1 t2 k1 k2 h1 h2 => hi.serialInj t1 t2 k1 k2 (htok _ _ h1) (htok _ _ h2),
          serialBelow := fun t' k' h' => hi.serialBelow t' k' (htok t' k' h') }

theorem reginv_bstep {σ : BSt} (hi : RegInv σ) (s : BStmt) (hok : (bstep σ s).err = none) :
    RegInv (bstep σ s) := by
  cases s with
  | copyIn t b h =>
    obtain ⟨_, ht, _, _, he⟩ := bstep_copyIn_ok hok
    rw [he]; exact reginv_start hi ht
  | wait t =>
    obtain ⟨_, k, ht, hs, he⟩ := bstep_wait_ok hok
    rw [he]; exact reginv_wait hi ht hs
  | load b =>
    obtain ⟨_, _, he⟩ := bstep_load_ok hok
    rw [he]
    exact { chain := hi.chain, desc := hi.desc, below := hi.below, tokBelow := hi.tokBelow,
            tokIn := hi.tokIn, serialInj := hi.serialInj, serialBelow := hi.serialBelow }
  | store b =>
    obtain ⟨_, _, he⟩ := bstep_store_ok hok
    rw [he]
    exact { chain := hi.chain, desc := hi.desc, below := hi.below, tokBelow := hi.tokBelow,
            tokIn := hi.tokIn, serialInj := hi.serialInj, serialBelow := hi.serialBelow }
  | drop t =>
    obtain ⟨_, _, he⟩ := bstep_drop_ok hok
    rw [he]; exact reginv_untok hi _
  | forget t =>
    obtain ⟨_, _, he⟩ := bstep_forget_ok hok
    rw [he]; exact reginv_untok hi σ.late
  | enter =>
    obtain ⟨_, he⟩ := bstep_enter_ok hok
    obtain ⟨f, fs, hfr⟩ := frames_cons hi
    rw [he]
    constructor
    · show Chain σ.count (⟨σ.next, σ.count, []⟩ :: σ.frames)
      rw [hfr]; exact ⟨by simp, by rw [← hfr]; exact hi.chain⟩
    · show Desc (⟨σ.next, σ.count, []⟩ :: σ.frames)
      exact ⟨fun g hg => hi.below g hg, hi.desc⟩
    · intro g hg
      simp only [BSt.emit, List.mem_cons] at hg
      rcases hg with rfl | hg
      · show σ.next < σ.next + 1; omega
      · have := hi.below g hg; show g.scope < σ.next + 1; omega
    · intro t k h; have := hi.tokBelow t k h; show k.scope < σ.next + 1; omega
    · intro t k h g hg hs
      simp only [BSt.emit, List.mem_cons] at hg
      rcases hg with rfl | hg
      · have := hi.tokBelow t k h; simp at hs; omega
      · exact hi.tokIn t k h g hg hs
    · exact hi.serialInj
    · exact hi.serialBelow
  | leave =>
    obtain ⟨_, f, g, rest, hfr, hc, he⟩ := bstep_leave_ok hok
    have hch := hi.chain; rw [hfr] at hch
    have hdesc := hi.desc; rw [hfr] at hdesc
    rw [he]
    constructor
    · show Chain σ.count (g :: rest); rw [hc]; exact hch.2
    · exact hdesc.2
    · intro g' hg'; exact hi.below g' (by rw [hfr]; exact List.mem_cons_of_mem _ hg')
    · exact hi.tokBelow
    · intro t k h g' hg' hs; exact hi.tokIn t k h g' (by rw [hfr]; exact List.mem_cons_of_mem _ hg') hs
    · exact hi.serialInj
    · exact hi.serialBelow

theorem reginv_bexec (p : List BStmt) : ∀ σ : BSt, RegInv σ → (bexec σ p).err = none →
    RegInv (bexec σ p) := by
  induction p with
  | nil => intro σ hi _; exact hi
  | cons s p ih =>
    intro σ hi hok
    have h1 := reginv_bstep hi s (bexec_ok_head hok)
    rw [bexec_cons] at hok ⊢
    exact ih _ h1 hok

/-- A token is waited for only in the region that started it (the check of `Dma::wait`). -/
theorem wait_in_start_region {σ : BSt} {t : Nat} {k : Tok} (hok : (bstep σ (.wait t)).err = none)
    (ht : σ.tok t = some k) : k.scope = σ.cur := by
  obtain ⟨_, k', ht', hs, _⟩ := bstep_wait_ok hok
  rw [ht] at ht'; cases ht'; exact hs

/-- **Regions**: when the builder accepts the end of a region, no DMA the region started is in
flight (waited for, not dropped nor forgotten: `pending` is empty) and no live token belongs to
it. The count of `tpu-kernel` and the scope check of `tpu-kiln` give it together. -/
theorem leave_closes {σ : BSt} (hi : RegInv σ) (hok : (bstep σ .leave).err = none) :
    ∃ f g rest, σ.frames = f :: g :: rest ∧ f.pending = [] ∧
      ∀ t k, σ.tok t = some k → k.scope ≠ f.scope := by
  obtain ⟨_, f, g, rest, hfr, hc, _⟩ := bstep_leave_ok hok
  have hch := hi.chain; rw [hfr] at hch
  have hlen : f.pending.length = 0 := by have := hch.1; omega
  have hnil : f.pending = [] := by
    cases hp : f.pending with
    | nil => rfl
    | cons _ _ => simp [hp] at hlen
  refine ⟨f, g, rest, hfr, hnil, ?_⟩
  intro t k ht hs
  have := hi.tokIn t k ht f (by rw [hfr]; simp) hs.symm
  rw [hnil] at this; simp at this

theorem exec_append (c : Cfg) (σ : St) (p q : List Stmt) :
    exec c σ (p ++ q) = exec c (exec c σ p) q := by
  simp [exec, List.foldl_append]

/-- ... and so in sugared programs: at every `leave` of an accepted sugared program, the state
reached is a state of the present API, where `leave_closes` holds. -/
theorem sugar_leave_closes (c : Cfg) (phys : Nat → Nat) (p q : List Stmt)
    (hn : NoTmp (p ++ [.base .leave] ++ q)) (hok : (run c phys (p ++ [.base .leave] ++ q)).b.err = none) :
    ∃ f g rest, (run c phys p).b.frames = f :: g :: rest ∧ f.pending = [] ∧
      ∀ t k, (run c phys p).b.tok t = some k → k.scope ≠ f.scope := by
  have hok1 : (run c phys (p ++ [.base .leave])).b.err = none := by
    by_cases h : (run c phys (p ++ [.base .leave])).b.err = none
    · exact h
    · unfold run at hok h; rw [exec_append, exec_poisoned h] at hok; exact absurd hok h
  have hokp : (run c phys p).b.err = none := by
    by_cases h : (run c phys p).b.err = none
    · exact h
    · unfold run at hok1 h; rw [exec_append, exec_poisoned h] at hok1; exact absurd hok1 h
  have hnp : NoTmp p := fun s hs => hn s (by simp [hs])
  have hsim := exec_sim c p (St.init phys) hnp rfl hokp
  have hreg : RegInv (run c phys p).b := by
    unfold run; rw [hsim]
    exact reginv_bexec _ _ (reginv_init phys) (by rw [← hsim]; exact hokp)
  have hleave : (bstep (run c phys p).b .leave).err = none := by
    unfold run at hok1 hreg ⊢
    rw [exec_append] at hok1
    have hstep : (step c (exec c (St.init phys) p) (.base .leave)).b.err = none := hok1
    have hokp' : (exec c (St.init phys) p).b.err = none := hokp
    have hs : step c (exec c (St.init phys) p) (.base .leave) =
        { exec c (St.init phys) p with b := bstep (exec c (St.init phys) p).b .leave } := by
      simp [step, hokp', loanConflict]
    rw [hs] at hstep; exact hstep
  exact leave_closes hreg hleave

/-! ## Guarantee 3: a borrowing witness is never stale -/

theorem bfetch_ok {σ : BSt} {b h : Nat} (hok : (bfetch σ b h).err = none) :
    σ.err = none ∧ σ.held b = true ∧ σ.semHeld h = true ∧
      bfetch σ b h =
        BSt.emit { σ with gen := upd σ.gen b (σ.gen b + 1), serial := σ.serial + 1,
                          flight := upd σ.flight h none }
          [.start b (σ.phys h), .wait b (σ.phys h)] := by
  by_cases he : σ.err = none
  · by_cases hc : σ.held b = true ∧ σ.semHeld h = true
    · exact ⟨he, hc.1, hc.2, by simp [bfetch, he, hc]⟩
    · have : bfetch σ b h = fail σ .inFlight := by
        simp only [bfetch, he, Option.isSome_none, Bool.false_eq_true, ite_false]
        rw [ite_eq_right hc]
      rw [this] at hok; simp [fail] at hok
  · have : bfetch σ b h = σ := by simp [bfetch, Option.ne_none_iff_isSome.mp he]
    rw [this] at hok; exact absurd hok he

/-- Each live witness holds the loan of its buffer and was made for its current fill; one
witness per buffer (`Filled<'b>` holds the `&'b mut` of its `Dma`); a buffer a token holds
is lent to no witness, held by no one else, and held by one token at most. -/
structure WitInv (σ : St) : Prop where
  cur : ∀ w k, σ.wit w = some k → σ.lent k.buf = true ∧ k.gen = σ.b.gen k.buf
  uniq : ∀ w w' k k', σ.wit w = some k → σ.wit w' = some k' → k.buf = k'.buf → w = w'
  tokFree : ∀ t k, σ.b.tok t = some k → σ.lent k.buf = false
  tokHeld : ∀ t k, σ.b.tok t = some k → σ.b.held k.buf = false
  tokBuf : ∀ t t' k k', σ.b.tok t = some k → σ.b.tok t' = some k' → k.buf = k'.buf → t = t'

theorem witinv_init (phys : Nat → Nat) : WitInv (St.init phys) where
  cur := by simp [St.init]
  uniq := by simp [St.init]
  tokFree := by simp [St.init, BSt.init]
  tokHeld := by simp [St.init, BSt.init]
  tokBuf := by simp [St.init, BSt.init]

/-- A statement that changes neither fills nor held buffers, and only removes tokens. -/
theorem witinv_subtok {σ : St} (hi : WitInv σ) (b' : BSt) (hh : b'.held = σ.b.held)
    (hg : b'.gen = σ.b.gen) (ht : ∀ t k, b'.tok t = some k → σ.b.tok t = some k) :
    WitInv { σ with b := b' } where
  cur := fun w k hw => by have := hi.cur w k hw; simp only [hg]; exact this
  uniq := hi.uniq
  tokFree := fun t k h => hi.tokFree t k (ht t k h)
  tokHeld := fun t k h => by simp only [hh]; exact hi.tokHeld t k (ht t k h)
  tokBuf := fun t t' k k' h h' => hi.tokBuf t t' k k' (ht t k h) (ht t' k' h')

theorem witinv_base {c : Cfg} {σ : St} (hb : c.borrowing = true) (hi : WitInv σ) (s : BStmt)
    (hl : loanConflict c σ s = false) (hok : (bstep σ.b s).err = none) :
    WitInv { σ with b := bstep σ.b s } := by
  cases s with
  | copyIn t b h =>
    obtain ⟨_, ht, hbh, _, he⟩ := bstep_copyIn_ok hok
    have hlb : σ.lent b = false := by simpa [loanConflict, hb] using hl
    rw [he]
    have htok : ∀ t' k', (bstart σ.b t b h).tok t' = some k' →
        (t' = t ∧ k'.buf = b) ∨ (t' ≠ t ∧ σ.b.tok t' = some k') := by
      intro t' k' h'
      simp only [bstart, BSt.emit] at h'
      by_cases e : t' = t
      · subst e; simp at h'; exact Or.inl ⟨rfl, by rw [← h']⟩
      · rw [upd_other _ _ _ _ e] at h'; exact Or.inr ⟨e, h'⟩
    have hold : ∀ t' k', σ.b.tok t' = some k' → k'.buf ≠ b := by
      intro t' k' h' e; have := hi.tokHeld t' k' h'; rw [e, hbh] at this; cases this
    refine { cur := hi.cur, uniq := hi.uniq, tokFree := ?_, tokHeld := ?_, tokBuf := ?_ }
    · intro t' k' h'
      rcases htok t' k' h' with ⟨_, hk⟩ | ⟨_, h'⟩
      · show σ.lent k'.buf = false; rw [hk]; exact hlb
      · exact hi.tokFree t' k' h'
    · intro t' k' h'
      show upd σ.b.held b false k'.buf = false
      rcases htok t' k' h' with ⟨_, hk⟩ | ⟨_, h'⟩
      · rw [hk]; simp
      · rw [upd_other _ _ _ _ (hold t' k' h')]; exact hi.tokHeld t' k' h'
    · intro t1 t2 k1 k2 h1 h2 hs
      rcases htok t1 k1 h1 with ⟨e1, hk1⟩ | ⟨e1, h1⟩ <;>
        rcases htok t2 k2 h2 with ⟨e2, hk2⟩ | ⟨e2, h2⟩
      · rw [e1, e2]
      · exact absurd (hs.symm.trans hk1) (hold t2 k2 h2)
      · exact absurd (hs.trans hk2) (hold t1 k1 h1)
      · exact hi.tokBuf _ _ _ _ h1 h2 hs
  | wait t =>
    obtain ⟨_, k, ht, _, he⟩ := bstep_wait_ok hok
    rw [he]
    have hfree := hi.tokFree t k ht
    have htok : ∀ t' k', (bwaitTok σ.b t k).tok t' = some k' → t' ≠ t ∧ σ.b.tok t' = some k' := by
      intro t' k' h'
      simp only [bwaitTok, BSt.emit] at h'
      by_cases e : t' = t
      · subst e; simp at h'
      · rw [upd_other _ _ _ _ e] at h'; exact ⟨e, h'⟩
    refine { cur := ?_, uniq := hi.uniq, tokFree := ?_, tokHeld := ?_, tokBuf := ?_ }
    · intro w k' hw
      obtain ⟨hl', hg⟩ := hi.cur w k' hw
      have hne : k'.buf ≠ k.buf := fun e => by rw [e, hfree] at hl'; cases hl'
      refine ⟨hl', ?_⟩
      show k'.gen = upd σ.b.gen k.buf (σ.b.gen k.buf + 1) k'.buf
      rw [upd_other _ _ _ _ hne]; exact hg
    · intro t' k' h'; exact hi.tokFree t' k' (htok t' k' h').2
    · intro t' k' h'
      obtain ⟨e, h'⟩ := htok t' k' h'
      have hne : k'.buf ≠ k.buf := fun hb' => e (hi.tokBuf _ _ _ _ h' ht hb')
      show upd σ.b.held k.buf true k'.buf = false
      rw [upd_other _ _ _ _ hne]; exact hi.tokHeld t' k' h'
    · intro t1 t2 k1 k2 h1 h2 hs
      exact hi.tokBuf _ _ _ _ (htok t1 k1 h1).2 (htok t2 k2 h2).2 hs
  | load b =>
    obtain ⟨_, _, he⟩ := bstep_load_ok hok
    rw [he]; exact witinv_subtok hi _ rfl rfl (fun _ _ h => h)
  | store b =>
    obtain ⟨_, _, he⟩ := bstep_store_ok hok
    rw [he]; exact witinv_subtok hi _ rfl rfl (fun _ _ h => h)
  | drop t =>
    obtain ⟨_, _, he⟩ := bstep_drop_ok hok
    rw [he]
    refine witinv_subtok hi _ rfl rfl (fun t' k' h' => ?_)
    change upd σ.b.tok t none t' = some k' at h'
    by_cases e : t' = t
    · subst e; simp at h'
    · rwa [upd_other _ _ _ _ e] at h'
  | forget t =>
    obtain ⟨_, _, he⟩ := bstep_forget_ok hok
    rw [he]
    refine witinv_subtok hi _ rfl rfl (fun t' k' h' => ?_)
    change upd σ.b.tok t none t' = some k' at h'
    by_cases e : t' = t
    · subst e; simp at h'
    · rwa [upd_other _ _ _ _ e] at h'
  | enter =>
    obtain ⟨_, he⟩ := bstep_enter_ok hok
    rw [he]; exact witinv_subtok hi _ rfl rfl (fun _ _ h => h)
  | leave =>
    obtain ⟨_, _, _, _, _, _, he⟩ := bstep_leave_ok hok
    rw [he]; exact witinv_subtok hi _ rfl rfl (fun _ _ h => h)

theorem witinv_fetch {σ : St} {b h : Nat} (hi : WitInv σ) (hlb : σ.lent b = false)
    (hok : (bfetch σ.b b h).err = none) : WitInv { σ with b := bfetch σ.b b h } := by
  obtain ⟨_, _, _, he⟩ := bfetch_ok hok
  rw [he]
  refine { cur := ?_, uniq := hi.uniq, tokFree := hi.tokFree, tokHeld := hi.tokHeld,
           tokBuf := hi.tokBuf }
  intro w k hw
  obtain ⟨hl', hg⟩ := hi.cur w k hw
  have hne : k.buf ≠ b := fun e => by rw [e, hlb] at hl'; cases hl'
  refine ⟨hl', ?_⟩
  show k.gen = upd σ.b.gen b (σ.b.gen b + 1) k.buf
  rw [upd_other _ _ _ _ hne]; exact hg

theorem witinv_mkWit {σ : St} {w buf : Nat} (hi : WitInv σ) (hlb : σ.lent buf = false)
    (hnt : ∀ t k, σ.b.tok t = some k → k.buf ≠ buf) (hok : (mkWit σ w buf).b.err = none) :
    WitInv (mkWit σ w buf) ∧ (mkWit σ w buf).stale = σ.stale := by
  have he : σ.b.err = none := by
    by_cases h : σ.b.err = none
    · exact h
    · have : mkWit σ w buf = σ := by simp [mkWit, Option.ne_none_iff_isSome.mp h]
      rw [this] at hok; exact absurd hok h
  have hs : σ.b.err.isSome = false := by simp [he]
  cases hw : σ.wit w with
  | some _ =>
    have : mkWit σ w buf = failS σ .noValue := by simp [mkWit, hs, hw]
    rw [this] at hok; simp [failS, fail] at hok
  | none =>
    have hm : mkWit σ w buf = { σ with wit := upd σ.wit w (some ⟨buf, σ.b.gen buf, σ.b.cur⟩),
                                       lent := upd σ.lent buf true } := by
      simp [mkWit, hs, hw]
    rw [hm]
    refine ⟨{ cur := ?_, uniq := ?_, tokFree := ?_, tokHeld := hi.tokHeld, tokBuf := hi.tokBuf },
      rfl⟩
    · intro w' k' hw'
      change upd σ.wit w (some ⟨buf, σ.b.gen buf, σ.b.cur⟩) w' = some k' at hw'
      by_cases e : w' = w
      · subst e; simp at hw'; subst hw'; simp
      · rw [upd_other _ _ _ _ e] at hw'
        obtain ⟨hl', hg⟩ := hi.cur w' k' hw'
        have hne : k'.buf ≠ buf := fun e' => by rw [e', hlb] at hl'; cases hl'
        exact ⟨by show upd σ.lent buf true k'.buf = true; rw [upd_other _ _ _ _ hne]; exact hl', hg⟩
    · intro w1 w2 k1 k2 h1 h2 hb
      change upd σ.wit w (some ⟨buf, σ.b.gen buf, σ.b.cur⟩) w1 = some k1 at h1
      change upd σ.wit w (some ⟨buf, σ.b.gen buf, σ.b.cur⟩) w2 = some k2 at h2
      have old : ∀ w' k', w' ≠ w → upd σ.wit w (some ⟨buf, σ.b.gen buf, σ.b.cur⟩) w' = some k' →
          k'.buf ≠ buf := by
        intro w' k' e h' e'
        rw [upd_other _ _ _ _ e] at h'
        have := (hi.cur w' k' h').1; rw [e', hlb] at this; cases this
      by_cases e1 : w1 = w
      · by_cases e2 : w2 = w
        · rw [e1, e2]
        · subst e1; simp at h1; subst h1
          exact absurd hb.symm (old w2 k2 e2 h2)
      · by_cases e2 : w2 = w
        · subst e2; simp at h2; subst h2
          exact absurd hb (old w1 k1 e1 h1)
        · rw [upd_other _ _ _ _ e1] at h1; rw [upd_other _ _ _ _ e2] at h2
          exact hi.uniq _ _ _ _ h1 h2 hb
    · intro t k ht
      show upd σ.lent buf true k.buf = false
      rw [upd_other _ _ _ _ (hnt t k ht)]; exact hi.tokFree t k ht

theorem witinv_waitW1 {c : Cfg} {σ : St} {t w : Nat} (hb : c.borrowing = true) (hi : WitInv σ)
    (hok : (waitW1 σ t w).b.err = none) :
    WitInv (waitW1 σ t w) ∧ (waitW1 σ t w).stale = σ.stale := by
  have he : σ.b.err = none := by
    by_cases h : σ.b.err = none
    · exact h
    · rw [waitW1_poisoned h] at hok; exact absurd hok h
  have hs : σ.b.err.isSome = false := by simp [he]
  cases ht : σ.b.tok t with
  | none =>
    have : waitW1 σ t w = failS σ .noValue := by simp [waitW1, hs, ht]
    rw [this] at hok; simp [failS, fail] at hok
  | some k =>
    have hw : waitW1 σ t w = mkWit { σ with b := bstep σ.b (.wait t) } w k.buf := by
      simp [waitW1, hs, ht]
    rw [hw] at hok ⊢
    have hok1 : (bstep σ.b (.wait t)).err = none := by
      by_cases h : (bstep σ.b (.wait t)).err = none
      · exact h
      · have : mkWit { σ with b := bstep σ.b (.wait t) } w k.buf =
            { σ with b := bstep σ.b (.wait t) } := by
          simp [mkWit, Option.ne_none_iff_isSome.mp h]
        rw [this] at hok; exact absurd hok h
    have hi1 := witinv_base hb hi (.wait t) rfl hok1
    obtain ⟨_, k', ht', _, he1⟩ := bstep_wait_ok hok1
    rw [ht] at ht'; cases ht'
    refine witinv_mkWit hi1 (hi.tokFree t k ht) ?_ hok
    intro t' k' h'
    change (bstep σ.b (.wait t)).tok t' = some k' at h'
    rw [he1] at h'
    simp only [bwaitTok, BSt.emit] at h'
    by_cases e : t' = t
    · subst e; simp at h'
    · rw [upd_other _ _ _ _ e] at h'
      exact fun hb' => e (hi.tokBuf _ _ _ _ h' ht hb')

theorem witinv_waits {c : Cfg} (hb : c.borrowing = true) (ts : List Nat) : ∀ σ : St, WitInv σ →
    (bexec σ.b (ts.map BStmt.wait)).err = none →
    WitInv { σ with b := bexec σ.b (ts.map BStmt.wait) } := by
  induction ts with
  | nil => intro σ hi _; exact hi
  | cons t ts ih =>
    intro σ hi hok
    simp only [List.map_cons] at hok ⊢
    have h1 := bexec_ok_head hok
    have hi1 := witinv_base (c := c) hb hi (.wait t) rfl h1
    rw [bexec_cons] at hok ⊢
    exact ih { σ with b := bstep σ.b (.wait t) } hi1 hok

theorem witinv_foldW {c : Cfg} (hb : c.borrowing = true) (tws : List (Nat × Nat)) :
    ∀ σ : St, WitInv σ → (tws.foldl (fun σ p => waitW1 σ p.1 p.2) σ).b.err = none →
    WitInv (tws.foldl (fun σ p => waitW1 σ p.1 p.2) σ) ∧
      (tws.foldl (fun σ p => waitW1 σ p.1 p.2) σ).stale = σ.stale := by
  induction tws with
  | nil => intro σ hi _; exact ⟨hi, rfl⟩
  | cons p rest ih =>
    intro σ hi hok
    simp only [List.foldl_cons] at hok ⊢
    have h1 : (waitW1 σ p.1 p.2).b.err = none := by
      by_cases hne : (waitW1 σ p.1 p.2).b.err = none
      · exact hne
      · rw [foldW_poisoned hne] at hok; exact absurd hok hne
    obtain ⟨hi1, hs1⟩ := witinv_waitW1 (c := c) hb hi h1
    obtain ⟨hi2, hs2⟩ := ih _ hi1 hok
    exact ⟨hi2, hs2.trans hs1⟩

theorem witinv_step {c : Cfg} {σ : St} (hb : c.borrowing = true) (hi : WitInv σ) (s : Stmt)
    (hok : (step c σ s).b.err = none) : WitInv (step c σ s) ∧ (step c σ s).stale = σ.stale := by
  have he : σ.b.err = none := by
    by_cases hne : σ.b.err = none
    · exact hne
    · rw [step_poisoned hne] at hok; exact absurd hok hne
  have hs : σ.b.err.isSome = false := by simp [he]
  cases s with
  | base s =>
    by_cases hl : loanConflict c σ s = true
    · simp [step, hs, hl, failS, fail] at hok
    · have hl' : loanConflict c σ s = false := by simpa using hl
      have hst : step c σ (.base s) = { σ with b := bstep σ.b s } := by simp [step, hs, hl']
      rw [hst] at hok ⊢
      exact ⟨witinv_base hb hi s hl' hok, rfl⟩
  | fetch b h =>
    by_cases hl : (c.borrowing && σ.lent b) = true
    · simp [step, hs, hl, failS, fail] at hok
    · have hlb : σ.lent b = false := by simpa [hb] using hl
      have hst : step c σ (.fetch b h) = { σ with b := bfetch σ.b b h } := by
        simp [step, hs, hb, hlb]
      rw [hst] at hok ⊢
      exact ⟨witinv_fetch hi hlb hok, rfl⟩
  | fetchW b h w =>
    by_cases hl : (c.borrowing && σ.lent b) = true
    · simp [step, hs, hl, failS, fail] at hok
    · have hlb : σ.lent b = false := by simpa [hb] using hl
      have hst : step c σ (.fetchW b h w) = mkWit { σ with b := bfetch σ.b b h } w b := by
        simp [step, hs, hb, hlb]
      rw [hst] at hok ⊢
      have hok1 : (bfetch σ.b b h).err = none := by
        have hmb := mkWit_b _ _ _ hok
        rw [hmb] at hok; exact hok
      obtain ⟨_, hbh, _, _⟩ := bfetch_ok hok1
      have hi1 := witinv_fetch hi hlb hok1
      refine witinv_mkWit hi1 hlb ?_ hok
      intro t k ht e
      have := hi.tokHeld t k (by rw [bfetch_tok] at ht; exact ht)
      rw [e, hbh] at this; cases this
  | waitW t w =>
    have hst : step c σ (.waitW t w) = waitW1 σ t w := by simp [step, hs]
    rw [hst] at hok ⊢
    exact witinv_waitW1 hb hi hok
  | waitAll ts =>
    have hst : step c σ (.waitAll ts) = { σ with b := bexec σ.b (ts.map BStmt.wait) } := by
      simp [step, hs]
    rw [hst] at hok ⊢
    exact ⟨witinv_waits hb ts σ hi hok, rfl⟩
  | waitAllW tws =>
    have hst : step c σ (.waitAllW tws) = tws.foldl (fun σ p => waitW1 σ p.1 p.2) σ := by
      simp [step, hs]
    rw [hst] at hok ⊢
    exact witinv_foldW hb tws σ hi hok
  | loadW w b =>
    cases hw : σ.wit w with
    | none => simp [step, hs, hw, failS, fail] at hok
    | some k =>
      by_cases hkb : k.buf = b
      · by_cases hc : (c.checkScope && !((σ.b.frames.map Frame.scope).contains k.scope)) = true
        · have hfail : step c σ (.loadW w b) = failS σ .escaped := by
            simp only [step, hs, hw, hkb, hc, Bool.false_eq_true, ne_eq, not_true_eq_false,
              ↓reduceIte]
          rw [hfail] at hok; simp [failS, fail] at hok
        · have hc' : (c.checkScope && !((σ.b.frames.map Frame.scope).contains k.scope)) = false := by
            simpa using hc
          have hst : step c σ (.loadW w b) =
              { σ with b := bstep σ.b (.load b),
                       stale := σ.stale ||
                         ((bstep σ.b (.load b)).err.isNone && k.gen != σ.b.gen b) } := by
            simp only [step, hs, hw, hkb, hc', Bool.false_eq_true, ite_false, ne_eq,
              not_true_eq_false]
          rw [hst] at hok ⊢
          obtain ⟨_, _, hle⟩ := bstep_load_ok hok
          have hg : k.gen = σ.b.gen b := by rw [← hkb]; exact (hi.cur w k hw).2
          refine ⟨?_, by simp [hg]⟩
          have := witinv_subtok hi (bstep σ.b (.load b)) (by rw [hle]; rfl) (by rw [hle]; rfl)
            (fun t k h => by rw [hle] at h; exact h)
          exact { cur := this.cur, uniq := this.uniq, tokFree := this.tokFree,
                  tokHeld := this.tokHeld, tokBuf := this.tokBuf }
      · simp [step, hs, hw, hkb, failS, fail] at hok
  | endW w =>
    cases hw : σ.wit w with
    | none => simp [step, hs, hw, failS, fail] at hok
    | some k =>
      have hst : step c σ (.endW w) =
          { σ with wit := upd σ.wit w none, lent := upd σ.lent k.buf false } := by
        simp [step, hs, hw]
      rw [hst]
      refine ⟨{ cur := ?_, uniq := ?_, tokFree := ?_, tokHeld := hi.tokHeld,
                tokBuf := hi.tokBuf }, rfl⟩
      · intro w' k' hw'
        change upd σ.wit w none w' = some k' at hw'
        by_cases e : w' = w
        · subst e; simp at hw'
        · rw [upd_other _ _ _ _ e] at hw'
          have hne : k'.buf ≠ k.buf := fun hb' => e (hi.uniq _ _ _ _ hw' hw hb')
          obtain ⟨hl', hg⟩ := hi.cur w' k' hw'
          exact ⟨by show upd σ.lent k.buf false k'.buf = true; rw [upd_other _ _ _ _ hne]; exact hl',
            hg⟩
      · intro w1 w2 k1 k2 h1 h2 hb'
        change upd σ.wit w none w1 = some k1 at h1
        change upd σ.wit w none w2 = some k2 at h2
        by_cases e1 : w1 = w
        · subst e1; simp at h1
        · by_cases e2 : w2 = w
          · subst e2; simp at h2
          · rw [upd_other _ _ _ _ e1] at h1; rw [upd_other _ _ _ _ e2] at h2
            exact hi.uniq _ _ _ _ h1 h2 hb'
      · intro t k' ht
        show upd σ.lent k.buf false k'.buf = false
        by_cases e : k'.buf = k.buf
        · rw [e]; simp
        · rw [upd_other _ _ _ _ e]; exact hi.tokFree t k' ht

theorem witinv_exec {c : Cfg} (hb : c.borrowing = true) (p : List Stmt) : ∀ σ : St, WitInv σ →
    (exec c σ p).b.err = none → WitInv (exec c σ p) ∧ (exec c σ p).stale = σ.stale := by
  induction p with
  | nil => intro σ hi _; exact ⟨hi, rfl⟩
  | cons s p ih =>
    intro σ hi hok
    obtain ⟨hi1, hs1⟩ := witinv_step hb hi s (exec_ok_head hok)
    rw [exec_cons] at hok ⊢
    obtain ⟨hi2, hs2⟩ := ih _ hi1 hok
    exact ⟨hi2, hs2.trans hs1⟩

/-- **No stale witness**: when `Filled` borrows its buffer, no witness of an accepted program
reads a later fill than the one it was made for. (`staleProg` above is the counterexample with
an owned witness.) -/
theorem no_stale_read (c : Cfg) (hb : c.borrowing = true) (phys : Nat → Nat) (p : List Stmt)
    (hok : (run c phys p).b.err = none) : (run c phys p).stale = false :=
  (witinv_exec hb p (St.init phys) (witinv_init phys) hok).2

end DmaSugar

#print axioms DmaSugar.bfetch_refines
#print axioms DmaSugar.exec_sim
#print axioms DmaSugar.device_safe
#print axioms DmaSugar.sugar_device_safe
#print axioms DmaSugar.wait_in_start_region
#print axioms DmaSugar.leave_closes
#print axioms DmaSugar.sugar_leave_closes
#print axioms DmaSugar.no_stale_read

