import Std

/-! Translation validation for straight-line, whole-tile f32 kernels.
Arithmetic is parametric: no replacement of floats by mathematical reals.
The Rust source-to-model extraction and Mosaic primitive semantics are trusted.
The certificate binds the target model to the exact emitted Mosaic string.
-/
namespace CompilerProof

inductive Bin where
  | add | sub | mul | div
  deriving DecidableEq, Repr

inductive Expr where
  | input (index : Nat)
  | binary (op : Bin) (lhs rhs : Expr)
  deriving DecidableEq, Repr

inductive Instr where
  | load (input : Nat)
  | binary (op : Bin) (lhs rhs : Nat)
  | store (output value : Nat)
  deriving DecidableEq, Repr

abbrev Trace (α : Type) := List (Nat × α)

def eval (input : Nat → α) (op : Bin → α → α → α) : Expr → α
  | .input i => input i
  | .binary b x y => op b (eval input op x) (eval input op y)

def mapTrace (f : α → β) (events : Trace α) : Trace β :=
  events.map fun (i, x) => (i, f x)

-- Independent concrete sequential semantics; a bad register reference fails.
def run (input : Nat → α) (op : Bin → α → α → α) :
    List Instr → List α → Option (Trace α)
  | [], _ => some []
  | .load i :: rest, regs => run input op rest (regs ++ [input i])
  | .binary b i j :: rest, regs => do
      let x ← regs[i]?
      let y ← regs[j]?
      run input op rest (regs ++ [op b x y])
  | .store i j :: rest, regs => do
      let x ← regs[j]?
      let events ← run input op rest regs
      pure ((i, x) :: events)

def symbolic (code : List Instr) : Option (Trace Expr) :=
  run Expr.input Expr.binary code []

def validate (source : Trace Expr) (code : List Instr) : Bool :=
  decide (symbolic code = some source)

-- Interpreter naturality links symbolic reconstruction to actual computation.
theorem run_map (f : α → β) (ia : Nat → α) (ib : Nat → β)
    (oa : Bin → α → α → α) (ob : Bin → β → β → β)
    (hi : ∀ i, ib i = f (ia i))
    (ho : ∀ b x y, ob b (f x) (f y) = f (oa b x y))
    (code : List Instr) (regs : List α) :
    run ib ob code (regs.map f) = (run ia oa code regs).map (mapTrace f) := by
  induction code generalizing regs with
  | nil => rfl
  | cons instruction rest ih =>
    cases instruction with
    | load i => simpa [run, hi, List.map_append] using ih (regs ++ [ia i])
    | binary b i j =>
      cases hx : regs[i]? with
      | none => simp [run, List.getElem?_map, hx]
      | some x =>
        cases hy : regs[j]? with
        | none => simp [run, List.getElem?_map, hx, hy]
        | some y =>
          simpa [run, List.getElem?_map, hx, hy, ho, List.map_append] using
            ih (regs ++ [oa b x y])
    | store i j =>
      cases hx : regs[j]? with
      | none => simp [run, List.getElem?_map, hx]
      | some x =>
        simp [run, List.getElem?_map, hx, ih]
        cases run ia oa rest regs <;> rfl

theorem validation_sound (source : Trace Expr) (code : List Instr)
    (accepted : validate source code = true)
    (input : Nat → α) (op : Bin → α → α → α) :
    run input op code [] = some (mapTrace (eval input op) source) := by
  have h : symbolic code = some source := by simpa [validate] using accepted
  have hm := run_map (eval input op) Expr.input input Expr.binary op
    (fun _ => rfl) (fun _ _ _ => rfl) code []
  change run Expr.input Expr.binary code [] = some source at h
  simpa only [List.map_nil, h, Option.map_some] using hm

structure Signature where
  name : String
  rows : Nat
  cols : Nat
  inputs : Nat
  outputs : Nat
  deriving Repr

private def mem (s : Signature) : String :=
  s!"memref<{s.rows}x{s.cols}xf32, #tpu.memory_space<vmem>>"
private def vec (s : Signature) : String := s!"vector<{s.rows}x{s.cols}xf32>"
private def value (r : Nat) : String := s!"%{r + 1}"
private def opName : Bin → String
  | .add => "addf" | .sub => "subf" | .mul => "mulf" | .div => "divf"
private def renderOps (s : Signature) : List Instr → Nat → List String
  | [], _ => []
  | .load i :: rest, n =>
      s!"    {value n} = \"stable_mosaic.vector.load\"(%arg{i}, %0, %0) : ({mem s}, index, index) -> {vec s}\n" :: renderOps s rest (n + 1)
  | .binary b i j :: rest, n =>
      s!"    {value n} = \"stable_mosaic.arith.{opName b}\"({value i}, {value j}) \{fastmath = #arith.fastmath<none>} : ({vec s}, {vec s}) -> {vec s}\n" :: renderOps s rest (n + 1)
  | .store i j :: rest, n =>
      s!"    \"stable_mosaic.tpu.vector_store\"({value j}, %arg{s.inputs + i}, %0, %0) \{add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : ({vec s}, {mem s}, index, index) -> ()\n" :: renderOps s rest n

-- Narrow canonical generic-MLIR grammar, version 17. Any byte difference fails.
def renderLines (s : Signature) (code : List Instr) : List String := Id.run do
  let args := (List.range (s.inputs + s.outputs)).map fun i => s!"%arg{i}: {mem s}"
  let types := List.replicate (s.inputs + s.outputs) (mem s)
  return ["\"builtin.module\"() ({\n", "  \"stable_mosaic.func.func\"() ({\n",
    "  ^bb0(" ++ String.intercalate ", " args ++ "):\n",
    "    %0 = \"stable_mosaic.arith.constant\"() {value = 0 : index} : () -> index\n"] ++
    renderOps s code 0 ++
    ["    \"stable_mosaic.func.return\"() : () -> ()\n",
    "  }) {dimension_semantics = [], function_type = (" ++ String.intercalate ", " types ++
    ") -> (), scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, sym_name = \"" ++ s.name ++
    "\", tpu.core_type = #tpu.core_type<tc>} : () -> ()\n",
    "}) {stable_mosaic.version = 17 : i64} : () -> ()\n"]

def render (s : Signature) (code : List Instr) : String := String.join (renderLines s code)

def validateArtifact (s : Signature) (source : Trace Expr)
    (code : List Instr) (actualMosaic : List String) : Bool :=
  validate source code && decide (actualMosaic = renderLines s code)

theorem artifact_validation_sound (s : Signature) (source : Trace Expr)
    (code : List Instr) (actual : List String)
    (accepted : validateArtifact s source code actual = true)
    (input : Nat → α) (op : Bin → α → α → α) :
    actual = renderLines s code ∧ run input op code [] = some (mapTrace (eval input op) source) := by
  have h : validate source code = true ∧ actual = renderLines s code := by
    simpa [validateArtifact, Bool.and_eq_true] using accepted
  exact ⟨h.2, validation_sound source code h.1 input op⟩

#print axioms run_map
#print axioms validation_sound
#print axioms artifact_validation_sound
end CompilerProof
