//! Runs the Mosaic text of a kernel on uniform arrays (every element of an
//! array equal), without a TPU: enough to check control flow, carried values
//! and operand order. Values are `f64`; booleans are 0 and 1.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::HashMap;
use std::iter::Peekable;

struct Op {
    results: Vec<String>,
    name: String,
    operands: Vec<String>,
    attributes: String,
    regions: Vec<Region>,
}

#[derive(Default)]
struct Region {
    arguments: Vec<String>,
    ops: Vec<Op>,
}

fn parse_op<'a>(line: &str, lines: &mut Peekable<impl Iterator<Item = &'a str>>) -> Op {
    let (results, rest) = match line.split_once(" = \"") {
        Some((lhs, rest)) if lhs.starts_with('%') => {
            let results = match lhs.split_once(':') {
                Some((name, count)) => {
                    (0..count.parse().unwrap()).map(|i| format!("{name}#{i}")).collect()
                }
                None => vec![lhs.to_owned()],
            };
            (results, rest)
        }
        _ => (Vec::new(), line.strip_prefix('"').unwrap()),
    };
    let (name, rest) = rest.split_once('"').unwrap();
    let rest = rest.strip_prefix('(').unwrap();
    let (operands, attributes) = rest.split_once(')').unwrap();
    let operands = operands.split(", ").filter(|s| !s.is_empty()).map(str::to_owned).collect();
    let mut regions = Vec::new();
    if attributes.trim_end().ends_with("({") {
        loop {
            let mut region = Region::default();
            loop {
                let line = lines.next().unwrap().trim();
                if let Some(arguments) = line.strip_prefix("^bb0(") {
                    region.arguments = arguments
                        .split('%')
                        .skip(1)
                        .map(|piece| format!("%{}", piece.split_once(':').unwrap().0))
                        .collect();
                } else if line == "}, {" || line.starts_with("})") {
                    regions.push(region);
                    if line.starts_with("})") {
                        let name = name.to_owned();
                        return Op {
                            results,
                            name,
                            operands,
                            attributes: line.to_owned(),
                            regions,
                        };
                    }
                    break;
                } else {
                    region.ops.push(parse_op(line, lines));
                }
            }
        }
    }
    Op { results, name: name.to_owned(), operands, attributes: attributes.to_owned(), regions }
}

/// The number in `value = N : type` or `value = dense<N>`.
fn constant(attributes: &str) -> f64 {
    let value = attributes.split_once("value = ").unwrap().1;
    let text = match value.strip_prefix("dense<") {
        Some(dense) => dense.split_once('>').unwrap().0,
        None => value.split_once(" : ").unwrap().0,
    };
    match text {
        "true" => 1.0,
        "false" => 0.0,
        number => number.parse().unwrap(),
    }
}

fn predicate(attributes: &str) -> i64 {
    let text = attributes.split_once("predicate = ").unwrap().1;
    text.split_once(" : ").unwrap().0.parse().unwrap()
}

struct Machine {
    values: HashMap<String, f64>,
    memory: HashMap<String, f64>,
}

impl Machine {
    fn get(&self, name: &str) -> f64 {
        *self.values.get(name).unwrap_or_else(|| panic!("undefined value {name}"))
    }

    /// Runs `region`; returns the values it yields.
    fn run(&mut self, region: &Region) -> Vec<f64> {
        for op in &region.ops {
            let short = op.name.strip_prefix("stable_mosaic.").unwrap_or(&op.name);
            let args: Vec<f64> =
                if short.starts_with("scf.") || short.starts_with("tpu.") || short == "vector.load"
                {
                    Vec::new()
                } else {
                    op.operands.iter().map(|o| self.get(o)).collect()
                };
            let results: Vec<f64> = match short {
                "scf.yield" | "scf.condition" => {
                    return op.operands.iter().map(|o| self.get(o)).collect();
                }
                "func.return" => return Vec::new(),
                "scf.for" => {
                    let (lower, upper, step) = (
                        self.get(&op.operands[0]) as i64,
                        self.get(&op.operands[1]) as i64,
                        self.get(&op.operands[2]) as i64,
                    );
                    let mut carry: Vec<f64> =
                        op.operands[3..].iter().map(|o| self.get(o)).collect();
                    let body = &op.regions[0];
                    let mut i = lower;
                    while i < upper {
                        self.values.insert(body.arguments[0].clone(), i as f64);
                        for (argument, value) in body.arguments[1..].iter().zip(&carry) {
                            self.values.insert(argument.clone(), *value);
                        }
                        carry = self.run(body);
                        i += step;
                    }
                    carry
                }
                "scf.if" => {
                    let branch = if self.get(&op.operands[0]) != 0.0 { 0 } else { 1 };
                    op.regions.get(branch).map(|region| self.run(region)).unwrap_or_default()
                }
                "scf.while" => {
                    let mut carry: Vec<f64> = op.operands.iter().map(|o| self.get(o)).collect();
                    let (before, after) = (&op.regions[0], &op.regions[1]);
                    loop {
                        for (argument, value) in before.arguments.iter().zip(&carry) {
                            self.values.insert(argument.clone(), *value);
                        }
                        let condition = self.run(before);
                        carry = condition[1..].to_vec();
                        if condition[0] == 0.0 {
                            break carry;
                        }
                        for (argument, value) in after.arguments.iter().zip(&carry) {
                            self.values.insert(argument.clone(), *value);
                        }
                        carry = self.run(after);
                    }
                }
                "vector.load" => vec![
                    *self
                        .memory
                        .get(&op.operands[0])
                        .unwrap_or_else(|| panic!("{} read before it is written", op.operands[0])),
                ],
                "tpu.vector_store" => {
                    let value = self.get(&op.operands[0]);
                    self.memory.insert(op.operands[1].clone(), value);
                    vec![]
                }
                "tpu.enqueue_dma" => {
                    let value = *self.memory.get(&op.operands[0]).unwrap();
                    self.memory.insert(op.operands[1].clone(), value);
                    vec![]
                }
                "tpu.wait_dma2" => vec![],
                "arith.constant" => vec![constant(&op.attributes)],
                "vector.broadcast" | "arith.sitofp" | "arith.extf" | "arith.truncf" => {
                    vec![args[0]]
                }
                "arith.fptosi" => vec![args[0].trunc()],
                "math.tanh" => vec![args[0].tanh()],
                "math.exp" => vec![args[0].exp()],
                "math.sqrt" => vec![args[0].sqrt()],
                "arith.addf" | "arith.addi" => vec![args[0] + args[1]],
                "arith.subf" | "arith.subi" => vec![args[0] - args[1]],
                "arith.mulf" | "arith.muli" => vec![args[0] * args[1]],
                "arith.divf" => vec![args[0] / args[1]],
                "arith.divsi" => vec![(args[0] / args[1]).trunc()],
                "arith.remsi" => vec![args[0] % args[1]],
                "arith.andi" => vec![((args[0] as i64) & (args[1] as i64)) as f64],
                "arith.ori" => vec![((args[0] as i64) | (args[1] as i64)) as f64],
                "arith.xori" => vec![((args[0] as i64) ^ (args[1] as i64)) as f64],
                "arith.shli" => vec![((args[0] as i32).wrapping_shl(args[1] as u32)) as f64],
                "arith.shrsi" => vec![((args[0] as i32).wrapping_shr(args[1] as u32)) as f64],
                "arith.maximumf" | "arith.maxsi" => vec![args[0].max(args[1])],
                "arith.minimumf" | "arith.minsi" => vec![args[0].min(args[1])],
                "arith.select" => vec![if args[0] != 0.0 { args[1] } else { args[2] }],
                "arith.cmpi" => {
                    let (a, b) = (args[0], args[1]);
                    let holds = match predicate(&op.attributes) {
                        0 => a == b,
                        1 => a != b,
                        2 => a < b,
                        3 => a <= b,
                        4 => a > b,
                        5 => a >= b,
                        p => panic!("unsigned cmpi predicate {p}"),
                    };
                    vec![f64::from(u8::from(holds))]
                }
                "arith.cmpf" => {
                    let (a, b) = (args[0], args[1]);
                    let holds = match predicate(&op.attributes) {
                        1 => a == b,
                        2 => a > b,
                        3 => a >= b,
                        4 => a < b,
                        5 => a <= b,
                        13 => a != b,
                        p => panic!("cmpf predicate {p}"),
                    };
                    vec![f64::from(u8::from(holds))]
                }
                other => panic!("the uniform interpreter does not know {other}"),
            };
            assert_eq!(results.len(), op.results.len(), "results of {}", op.name);
            for (name, value) in op.results.iter().zip(results) {
                self.values.insert(name.clone(), value);
            }
        }
        Vec::new()
    }
}

/// Runs the kernel in `mosaic` with `inputs` as its first arguments' uniform
/// values; returns the final value of each argument (`None` if never set).
pub fn run(mosaic: &str, inputs: &[f64]) -> Vec<Option<f64>> {
    let mut lines = mosaic.lines().map(str::trim).filter(|l| !l.is_empty()).peekable();
    let first = lines.next().unwrap();
    let module = parse_op(first, &mut lines);
    let function = &module.regions[0].ops[0];
    let body = &function.regions[0];
    let mut machine = Machine { values: HashMap::new(), memory: HashMap::new() };
    for (argument, value) in body.arguments.iter().zip(inputs) {
        machine.memory.insert(argument.clone(), *value);
    }
    machine.run(body);
    body.arguments.iter().map(|a| machine.memory.get(a).copied()).collect()
}
