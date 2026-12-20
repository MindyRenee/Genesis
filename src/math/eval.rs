//! Machine math over the wire — the body's calculator.
//!
//! The rest of `crate::math` is free functions over plain data; this
//! module is the same contract extended across IPC. The mind names an
//! operation (`"number_theory.gcd"`) and sends typed values; the
//! daemon answers with a typed value. Nothing here interprets —
//! parsing and phrasing stay on the Python side
//! (`parietal_lobe/math/engine.py`), exactly as the module docs
//! prescribe: Rust computes, the mind speaks.
//!
//! Wire layout — request payload::
//!
//!     [u16 op_len][op utf8 "module.function"]
//!     [u8 nargs] then nargs × [u8 tag][tag payload]
//!
//! Response payload::
//!
//!     [u8 status][value encoding when status == 1]
//!
//! Status bytes reuse the daemon's convention: values encode with
//! tags 0x00–0x7F so a response first byte ≥ 0x80 is always an error
//! (`error::PAYLOAD_TOO_SHORT`, `error::INVALID_VALUE`, or
//! `error::UNKNOWN_FUNCTION` for an op the registry does not know).

use crate::math::combinatorics as comb;
use crate::math::complex_analysis::{self, Complex};
use crate::math::geometry::{self, Point};
use crate::math::linear_algebra::{self, Matrix};
use crate::math::number_theory as nt;
use crate::math::real_analysis as ra;
use crate::math::trig;

// ─────────────────────────────────────────────────────────────────
//  Values
// ─────────────────────────────────────────────────────────────────

/// A typed mathematical value on the wire.
#[derive(Clone, Debug, PartialEq)]
pub enum MValue {
    Null,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Float(f64),
    /// Exact big integers (u128 combinatorial results) travel as
    /// decimal text — f64 would silently round them.
    Str(String),
    F64s(Vec<f64>),
    /// Plane points, each a pair.
    Points(Vec<Point>),
    Matrix(Vec<Vec<f64>>),
    /// Complex numbers as (re, im) pairs.
    Complexes(Vec<(f64, f64)>),
    U64s(Vec<u64>),
    I64s(Vec<i64>),
}

const TAG_NULL: u8 = 0;
const TAG_BOOL: u8 = 1;
const TAG_INT: u8 = 2;
const TAG_UINT: u8 = 3;
const TAG_FLOAT: u8 = 4;
const TAG_STR: u8 = 5;
const TAG_F64S: u8 = 6;
const TAG_POINTS: u8 = 7;
const TAG_MATRIX: u8 = 8;
const TAG_COMPLEXES: u8 = 9;
const TAG_U64S: u8 = 10;
const TAG_I64S: u8 = 11;

// ─────────────────────────────────────────────────────────────────
//  Codec
// ─────────────────────────────────────────────────────────────────

#[derive(Debug)]
pub enum DecodeError {
    Truncated,
    Invalid,
}

fn take<'a>(buf: &'a [u8], n: usize) -> Result<(&'a [u8], &'a [u8]), DecodeError> {
    if buf.len() < n {
        return Err(DecodeError::Truncated);
    }
    Ok(buf.split_at(n))
}

fn u16_at(buf: &[u8]) -> Result<(usize, &[u8]), DecodeError> {
    let (h, rest) = take(buf, 2)?;
    Ok((u16::from_le_bytes([h[0], h[1]]) as usize, rest))
}

fn u32_at(buf: &[u8]) -> Result<(usize, &[u8]), DecodeError> {
    let (h, rest) = take(buf, 4)?;
    Ok((
        u32::from_le_bytes(h.try_into().unwrap_or_default()) as usize,
        rest,
    ))
}

fn u64_at(buf: &[u8]) -> Result<(u64, &[u8]), DecodeError> {
    let (h, rest) = take(buf, 8)?;
    Ok((u64::from_le_bytes(h.try_into().unwrap_or_default()), rest))
}

fn f64_at(buf: &[u8]) -> Result<(f64, &[u8]), DecodeError> {
    let (h, rest) = take(buf, 8)?;
    Ok((f64::from_le_bytes(h.try_into().unwrap_or_default()), rest))
}

fn i64_at(buf: &[u8]) -> Result<(i64, &[u8]), DecodeError> {
    let (h, rest) = take(buf, 8)?;
    Ok((i64::from_le_bytes(h.try_into().unwrap_or_default()), rest))
}

fn push_f64s(out: &mut Vec<u8>, v: &[f64]) {
    out.extend_from_slice(&(v.len() as u32).to_le_bytes());
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

fn push_pairs(out: &mut Vec<u8>, v: &[(f64, f64)]) {
    out.extend_from_slice(&(v.len() as u32).to_le_bytes());
    for (a, b) in v {
        out.extend_from_slice(&a.to_le_bytes());
        out.extend_from_slice(&b.to_le_bytes());
    }
}

/// Decode one tagged value. Returns the value and the unread tail.
pub fn decode_value(buf: &[u8]) -> Result<(MValue, &[u8]), DecodeError> {
    let (tag, rest) = take(buf, 1)?;
    match tag[0] {
        TAG_NULL => Ok((MValue::Null, rest)),
        TAG_BOOL => {
            let (b, rest) = take(rest, 1)?;
            Ok((MValue::Bool(b[0] != 0), rest))
        }
        TAG_INT => {
            let (v, rest) = i64_at(rest)?;
            Ok((MValue::Int(v), rest))
        }
        TAG_UINT => {
            let (v, rest) = u64_at(rest)?;
            Ok((MValue::UInt(v), rest))
        }
        TAG_FLOAT => {
            let (v, rest) = f64_at(rest)?;
            Ok((MValue::Float(v), rest))
        }
        TAG_STR => {
            let (n, rest) = u32_at(rest)?;
            let (s, rest) = take(rest, n)?;
            let text = String::from_utf8(s.to_vec()).map_err(|_| DecodeError::Invalid)?;
            Ok((MValue::Str(text), rest))
        }
        TAG_F64S => {
            let (n, mut rest) = u32_at(rest)?;
            let mut v = Vec::with_capacity(n.min(1 << 20));
            for _ in 0..n {
                let (x, r) = f64_at(rest)?;
                v.push(x);
                rest = r;
            }
            Ok((MValue::F64s(v), rest))
        }
        TAG_POINTS | TAG_COMPLEXES => {
            let (n, mut rest) = u32_at(rest)?;
            let mut v = Vec::with_capacity(n.min(1 << 20));
            for _ in 0..n {
                let (a, r) = f64_at(rest)?;
                let (b, r) = f64_at(r)?;
                v.push((a, b));
                rest = r;
            }
            let val = if tag[0] == TAG_POINTS {
                MValue::Points(v)
            } else {
                MValue::Complexes(v)
            };
            Ok((val, rest))
        }
        TAG_MATRIX => {
            let (r, rest) = u32_at(rest)?;
            let (c, mut rest) = u32_at(rest)?;
            let n = r.saturating_mul(c);
            if n > (1 << 24) {
                return Err(DecodeError::Invalid);
            }
            let mut flat = Vec::with_capacity(n);
            for _ in 0..n {
                let (x, rr) = f64_at(rest)?;
                flat.push(x);
                rest = rr;
            }
            let rows: Vec<Vec<f64>> = flat.chunks(c.max(1)).map(|ch| ch.to_vec()).collect();
            Ok((MValue::Matrix(rows), rest))
        }
        TAG_U64S => {
            let (n, mut rest) = u32_at(rest)?;
            let mut v = Vec::with_capacity(n.min(1 << 20));
            for _ in 0..n {
                let (x, r) = u64_at(rest)?;
                v.push(x);
                rest = r;
            }
            Ok((MValue::U64s(v), rest))
        }
        TAG_I64S => {
            let (n, mut rest) = u32_at(rest)?;
            let mut v = Vec::with_capacity(n.min(1 << 20));
            for _ in 0..n {
                let (x, r) = i64_at(rest)?;
                v.push(x);
                rest = r;
            }
            Ok((MValue::I64s(v), rest))
        }
        _ => Err(DecodeError::Invalid),
    }
}

/// Encode a value (no status byte — the response wrapper adds it).
pub fn encode_value(out: &mut Vec<u8>, v: &MValue) {
    match v {
        MValue::Null => out.push(TAG_NULL),
        MValue::Bool(b) => {
            out.push(TAG_BOOL);
            out.push(*b as u8);
        }
        MValue::Int(i) => {
            out.push(TAG_INT);
            out.extend_from_slice(&i.to_le_bytes());
        }
        MValue::UInt(u) => {
            out.push(TAG_UINT);
            out.extend_from_slice(&u.to_le_bytes());
        }
        MValue::Float(f) => {
            out.push(TAG_FLOAT);
            out.extend_from_slice(&f.to_le_bytes());
        }
        MValue::Str(s) => {
            out.push(TAG_STR);
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        MValue::F64s(v) => {
            out.push(TAG_F64S);
            push_f64s(out, v);
        }
        MValue::Points(v) => {
            out.push(TAG_POINTS);
            push_pairs(out, v);
        }
        MValue::Matrix(rows) => {
            out.push(TAG_MATRIX);
            let r = rows.len() as u32;
            let c = rows.first().map(|row| row.len()).unwrap_or(0) as u32;
            out.extend_from_slice(&r.to_le_bytes());
            out.extend_from_slice(&c.to_le_bytes());
            for row in rows {
                for x in row {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
        MValue::Complexes(v) => {
            out.push(TAG_COMPLEXES);
            push_pairs(out, v);
        }
        MValue::U64s(v) => {
            out.push(TAG_U64S);
            out.extend_from_slice(&(v.len() as u32).to_le_bytes());
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        MValue::I64s(v) => {
            out.push(TAG_I64S);
            out.extend_from_slice(&(v.len() as u32).to_le_bytes());
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
}

/// Decode a full request payload into (op, args).
pub fn decode_request(buf: &[u8]) -> Result<(String, Vec<MValue>), DecodeError> {
    let (op_len, rest) = u16_at(buf)?;
    let (op_b, rest) = take(rest, op_len)?;
    let op = String::from_utf8(op_b.to_vec()).map_err(|_| DecodeError::Invalid)?;
    let (nargs_b, mut rest) = take(rest, 1)?;
    let nargs = nargs_b[0] as usize;
    let mut args = Vec::with_capacity(nargs.min(64));
    for _ in 0..nargs {
        let (v, r) = decode_value(rest)?;
        args.push(v);
        rest = r;
    }
    if !rest.is_empty() {
        return Err(DecodeError::Invalid);
    }
    Ok((op, args))
}

/// Encode an evaluation result into a response payload: status byte
/// 1 followed by the tagged value.
pub fn encode_response(v: &MValue) -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    out.push(1);
    encode_value(&mut out, v);
    out
}

// ─────────────────────────────────────────────────────────────────
//  Argument coercion
// ─────────────────────────────────────────────────────────────────

#[derive(Debug)]
pub enum EvalError {
    /// The op string names nothing in the registry.
    UnknownOp,
    /// The op exists but the arguments don't fit it.
    BadArgs(String),
}

impl EvalError {
    fn bad(msg: impl Into<String>) -> Self {
        Self::BadArgs(msg.into())
    }
}

fn arg<'a>(args: &'a [MValue], i: usize) -> Result<&'a MValue, EvalError> {
    args.get(i)
        .ok_or_else(|| EvalError::bad(format!("missing argument {i}")))
}

fn as_f64(v: &MValue) -> Result<f64, EvalError> {
    match v {
        MValue::Float(f) => Ok(*f),
        MValue::Int(i) => Ok(*i as f64),
        MValue::UInt(u) => Ok(*u as f64),
        _ => Err(EvalError::bad("expected a number")),
    }
}

fn as_u64(v: &MValue) -> Result<u64, EvalError> {
    match v {
        MValue::UInt(u) => Ok(*u),
        MValue::Int(i) if *i >= 0 => Ok(*i as u64),
        MValue::Float(f) if f.fract() == 0.0 && *f >= 0.0 => Ok(*f as u64),
        _ => Err(EvalError::bad("expected a non-negative integer")),
    }
}

fn as_i64(v: &MValue) -> Result<i64, EvalError> {
    match v {
        MValue::Int(i) => Ok(*i),
        MValue::UInt(u) => i64::try_from(*u).map_err(|_| EvalError::bad("integer too large")),
        MValue::Float(f) if f.fract() == 0.0 => Ok(*f as i64),
        _ => Err(EvalError::bad("expected an integer")),
    }
}

fn as_usize(v: &MValue) -> Result<usize, EvalError> {
    Ok(as_u64(v)? as usize)
}

fn as_f64s(v: &MValue) -> Result<Vec<f64>, EvalError> {
    match v {
        MValue::F64s(v) => Ok(v.clone()),
        MValue::U64s(v) => Ok(v.iter().map(|&x| x as f64).collect()),
        MValue::I64s(v) => Ok(v.iter().map(|&x| x as f64).collect()),
        _ => Err(EvalError::bad("expected a list of numbers")),
    }
}

fn as_u64s(v: &MValue) -> Result<Vec<u64>, EvalError> {
    match v {
        MValue::U64s(v) => Ok(v.clone()),
        MValue::F64s(v) => v
            .iter()
            .map(|&x| {
                if x.fract() == 0.0 && x >= 0.0 && x <= u64::MAX as f64 {
                    Ok(x as u64)
                } else {
                    Err(EvalError::bad("expected non-negative integers"))
                }
            })
            .collect(),
        _ => Err(EvalError::bad("expected a list of non-negative integers")),
    }
}

fn as_points(v: &MValue) -> Result<Vec<Point>, EvalError> {
    match v {
        MValue::Points(v) => Ok(v.clone()),
        _ => Err(EvalError::bad("expected a list of points")),
    }
}

fn as_matrix(v: &MValue) -> Result<Matrix, EvalError> {
    match v {
        MValue::Matrix(rows) => {
            Matrix::new(rows.clone()).ok_or_else(|| EvalError::bad("empty or ragged matrix"))
        }
        _ => Err(EvalError::bad("expected a matrix")),
    }
}

fn as_complexes(v: &MValue) -> Result<Vec<Complex>, EvalError> {
    match v {
        MValue::Complexes(v) => Ok(v.iter().map(|&(re, im)| Complex::new(re, im)).collect()),
        MValue::F64s(v) if v.len() % 2 == 0 => {
            Ok(v.chunks(2).map(|c| Complex::new(c[0], c[1])).collect())
        }
        _ => Err(EvalError::bad("expected complex numbers")),
    }
}

fn one_complex(v: &MValue) -> Result<Complex, EvalError> {
    let cs = as_complexes(v)?;
    cs.first()
        .copied()
        .ok_or_else(|| EvalError::bad("expected a complex number"))
}

fn one_point(v: &MValue) -> Result<Point, EvalError> {
    let ps = as_points(v)?;
    ps.first()
        .copied()
        .ok_or_else(|| EvalError::bad("expected a point"))
}

// ─────────────────────────────────────────────────────────────────
//  Result encoding
// ─────────────────────────────────────────────────────────────────

fn opt_f64(v: Option<f64>) -> MValue {
    v.map_or(MValue::Null, MValue::Float)
}

fn f64s(v: impl IntoIterator<Item = f64>) -> MValue {
    MValue::F64s(v.into_iter().collect())
}

fn u128_str(v: Option<u128>) -> MValue {
    v.map_or(MValue::Null, |x| MValue::Str(x.to_string()))
}

fn i64s(v: impl IntoIterator<Item = i64>) -> MValue {
    MValue::I64s(v.into_iter().collect())
}

fn u64s(v: impl IntoIterator<Item = u64>) -> MValue {
    MValue::U64s(v.into_iter().collect())
}

fn complexes(v: impl IntoIterator<Item = Complex>) -> MValue {
    MValue::Complexes(v.into_iter().map(|z| (z.re, z.im)).collect())
}

fn point_opt(v: Option<Point>) -> MValue {
    v.map_or(MValue::Null, |p| MValue::Points(vec![p]))
}

// ─────────────────────────────────────────────────────────────────
//  Dispatch
// ─────────────────────────────────────────────────────────────────

/// Evaluate `op` ("module.function") over typed arguments.
///
/// Only the data-carrying surface of `crate::math` is reachable —
/// functions that take Rust closures (`real_analysis`'s sampled
/// limit/continuity/integral family) stay inside the body, and the
/// structured faculties (proof formulas, topologies, relations,
/// groups) keep their own encodings for a later pass.
pub fn eval(op: &str, args: &[MValue]) -> Result<MValue, EvalError> {
    fn bad(msg: impl Into<String>) -> EvalError {
        EvalError::bad(msg)
    }
    Ok(match op {
        // ── number_theory ────────────────────────────────────
        "number_theory.gcd" => {
            MValue::UInt(nt::gcd(as_u64(arg(args, 0)?)?, as_u64(arg(args, 1)?)?))
        }
        "number_theory.lcm" => {
            MValue::UInt(nt::lcm(as_u64(arg(args, 0)?)?, as_u64(arg(args, 1)?)?))
        }
        "number_theory.extended_gcd" => {
            let (g, s, t) = nt::extended_gcd(as_i64(arg(args, 0)?)?, as_i64(arg(args, 1)?)?);
            i64s([g, s, t])
        }
        "number_theory.is_prime" => MValue::Bool(nt::is_prime(as_u64(arg(args, 0)?)?)),
        "number_theory.is_prime_mr" => MValue::Bool(nt::is_prime_mr(as_u64(arg(args, 0)?)?)),
        "number_theory.factorize" => {
            let pairs = nt::factorize(as_u64(arg(args, 0)?)?);
            if pairs.is_empty() {
                MValue::Str(String::new())
            } else {
                MValue::Str(
                    pairs
                        .iter()
                        .map(|&(p, e)| format!("{p}^{e}"))
                        .collect::<Vec<_>>()
                        .join("*"),
                )
            }
        }
        "number_theory.totient" => MValue::UInt(nt::totient(as_u64(arg(args, 0)?)?)),
        "number_theory.divisors" => u64s(nt::divisors(as_u64(arg(args, 0)?)?)),
        "number_theory.mod_pow" => MValue::UInt(nt::mod_pow(
            as_u64(arg(args, 0)?)?,
            as_u64(arg(args, 1)?)?,
            as_u64(arg(args, 2)?)?,
        )),
        "number_theory.mod_inverse" => opt_int(nt::mod_inverse(
            as_i64(arg(args, 0)?)?,
            as_i64(arg(args, 1)?)?,
        )),
        "number_theory.crt" => {
            let residues = as_f64s(arg(args, 0)?)?;
            if residues.len() % 2 != 0 {
                return Err(bad("crt expects (residue, modulus) pairs"));
            }
            let pairs: Vec<(u64, u64)> = residues
                .chunks(2)
                .map(|c| (c[0] as u64, c[1] as u64))
                .collect();
            nt::crt(&pairs).map_or(MValue::Null, |(r, m)| f64s([r as f64, m as f64]))
        }
        "number_theory.continued_fraction" => opt_i64s_vec(nt::continued_fraction(
            as_i64(arg(args, 0)?)?,
            as_i64(arg(args, 1)?)?,
        )),
        "number_theory.legendre" => {
            MValue::Int(nt::legendre(as_u64(arg(args, 0)?)?, as_u64(arg(args, 1)?)?))
        }
        "number_theory.solve_diophantine" => nt::solve_diophantine(
            as_i64(arg(args, 0)?)?,
            as_i64(arg(args, 1)?)?,
            as_i64(arg(args, 2)?)?,
        )
        .map_or(MValue::Null, |((x0, y0), (dx, dy))| i64s([x0, y0, dx, dy])),

        // ── combinatorics ────────────────────────────────────
        "combinatorics.factorial" => u128_str(comb::factorial(as_u64(arg(args, 0)?)?)),
        "combinatorics.factorial64" => MValue::UInt(comb::factorial64(as_u64(arg(args, 0)?)?)),
        "combinatorics.binomial" => u128_str(comb::binomial(
            as_u64(arg(args, 0)?)?,
            as_u64(arg(args, 1)?)?,
        )),
        "combinatorics.arrangements" => u128_str(comb::arrangements(
            as_u64(arg(args, 0)?)?,
            as_u64(arg(args, 1)?)?,
        )),
        "combinatorics.multinomial" => u128_str(comb::multinomial(
            as_u64(arg(args, 0)?)?,
            &as_u64s(arg(args, 1)?)?,
        )),
        "combinatorics.stars_and_bars" => u128_str(comb::stars_and_bars(
            as_u64(arg(args, 0)?)?,
            as_u64(arg(args, 1)?)?,
        )),
        "combinatorics.derangements" => u128_str(comb::derangements(as_u64(arg(args, 0)?)?)),
        "combinatorics.catalan" => u128_str(comb::catalan(as_u64(arg(args, 0)?)?)),
        "combinatorics.stirling2" => u128_str(comb::stirling2(
            as_u64(arg(args, 0)?)?,
            as_u64(arg(args, 1)?)?,
        )),
        "combinatorics.bell" => u128_str(comb::bell(as_u64(arg(args, 0)?)?)),
        "combinatorics.partitions" => u128_str(comb::partitions(as_u64(arg(args, 0)?)?)),
        "combinatorics.fibonacci" => u128_str(comb::fibonacci(as_u64(arg(args, 0)?)?)),
        "combinatorics.pigeonhole_holds" => MValue::Bool(comb::pigeonhole_holds(
            as_u64(arg(args, 0)?)?,
            as_u64(arg(args, 1)?)?,
            as_u64(arg(args, 2)?)?,
        )),
        "combinatorics.pigeonhole_min" => MValue::UInt(comb::pigeonhole_min(
            as_u64(arg(args, 0)?)?,
            as_u64(arg(args, 1)?)?,
        )),
        "combinatorics.power_set_size" => u128_str(comb::power_set_size(as_u64(arg(args, 0)?)?)),
        "combinatorics.degree_sequence_possible" => {
            MValue::Bool(comb::degree_sequence_possible(&as_u64s(arg(args, 0)?)?))
        }

        // ── linear_algebra ───────────────────────────────────
        "linear_algebra.dot" => opt_f64(linear_algebra::dot(
            &as_f64s(arg(args, 0)?)?,
            &as_f64s(arg(args, 1)?)?,
        )),
        "linear_algebra.norm" => MValue::Float(linear_algebra::norm(&as_f64s(arg(args, 0)?)?)),
        "linear_algebra.cross3" => {
            let a = as_f64s(arg(args, 0)?)?;
            let b = as_f64s(arg(args, 1)?)?;
            if a.len() != 3 || b.len() != 3 {
                return Err(bad("cross3 expects two 3-vectors"));
            }
            let c = linear_algebra::cross3([a[0], a[1], a[2]], [b[0], b[1], b[2]]);
            f64s(c)
        }
        "linear_algebra.vector_angle" => opt_f64(linear_algebra::vector_angle(
            &as_f64s(arg(args, 0)?)?,
            &as_f64s(arg(args, 1)?)?,
        )),
        "linear_algebra.cosine" => opt_f64(linear_algebra::cosine(
            &as_f64s(arg(args, 0)?)?,
            &as_f64s(arg(args, 1)?)?,
        )),
        "linear_algebra.eigenvalues_2x2" => {
            linear_algebra::eigenvalues_2x2(&as_matrix(arg(args, 0)?)?)
                .map_or(MValue::Null, |(l1, l2)| f64s([l1, l2]))
        }
        "linear_algebra.matrix_det" => opt_f64(as_matrix(arg(args, 0)?)?.det()),
        "linear_algebra.matrix_rank" => MValue::UInt(as_matrix(arg(args, 0)?)?.rank() as u64),
        "linear_algebra.matrix_transpose" => matrix_value(&as_matrix(arg(args, 0)?)?.transpose()),
        "linear_algebra.matrix_mul" => as_matrix(arg(args, 0)?)?
            .mul(&as_matrix(arg(args, 1)?)?)
            .map_or(MValue::Null, |m| matrix_value(&m)),
        "linear_algebra.matrix_apply" => as_matrix(arg(args, 0)?)?
            .apply(&as_f64s(arg(args, 1)?)?)
            .map_or(MValue::Null, |v| f64s(v)),
        "linear_algebra.matrix_solve" => as_matrix(arg(args, 0)?)?
            .solve(&as_f64s(arg(args, 1)?)?)
            .map_or(MValue::Null, |v| f64s(v)),

        // ── geometry ─────────────────────────────────────────
        "geometry.dist" => MValue::Float(geometry::dist(one_point(arg(args, 0)?)?, {
            let ps = as_points(arg(args, 1)?)?;
            *ps.first().ok_or_else(|| bad("expected a point"))?
        })),
        "geometry.dist2" => MValue::Float(geometry::dist2(one_point(arg(args, 0)?)?, {
            let ps = as_points(arg(args, 1)?)?;
            *ps.first().ok_or_else(|| bad("expected a point"))?
        })),
        "geometry.orient" => {
            let ps = as_points(arg(args, 0)?)?;
            if ps.len() != 3 {
                return Err(bad("orient expects 3 points"));
            }
            MValue::Float(geometry::orient(ps[0], ps[1], ps[2]))
        }
        "geometry.segments_cross" => {
            let ps = as_points(arg(args, 0)?)?;
            if ps.len() != 4 {
                return Err(bad("segments_cross expects 4 points"));
            }
            MValue::Bool(geometry::segments_cross(ps[0], ps[1], ps[2], ps[3]))
        }
        "geometry.shoelace2" => MValue::Float(geometry::shoelace2(&as_points(arg(args, 0)?)?)),
        "geometry.area" => MValue::Float(geometry::area(&as_points(arg(args, 0)?)?)),
        "geometry.perimeter" => MValue::Float(geometry::perimeter(&as_points(arg(args, 0)?)?)),
        "geometry.contains" => MValue::Bool(geometry::contains(
            &as_points(arg(args, 0)?)?,
            one_point(arg(args, 1)?)?,
        )),
        "geometry.convex_hull" => MValue::Points(geometry::convex_hull(&as_points(arg(args, 0)?)?)),
        "geometry.centroid" => point_opt(geometry::centroid(&as_points(arg(args, 0)?)?)),
        "geometry.mean_point" => point_opt(geometry::mean_point(&as_points(arg(args, 0)?)?)),
        "geometry.circumcenter" => {
            let ps = as_points(arg(args, 0)?)?;
            if ps.len() != 3 {
                return Err(bad("circumcenter expects 3 points"));
            }
            point_opt(geometry::circumcenter(ps[0], ps[1], ps[2]))
        }
        "geometry.closest_pair" => geometry::closest_pair(&as_points(arg(args, 0)?)?)
            .map_or(MValue::Null, |(a, b, d)| f64s([a.0, a.1, b.0, b.1, d])),

        // ── trig ─────────────────────────────────────────────
        "trig.deg" => MValue::Float(trig::deg(as_f64(arg(args, 0)?)?)),
        "trig.rad" => MValue::Float(trig::rad(as_f64(arg(args, 0)?)?)),
        "trig.normalize" => MValue::Float(trig::normalize(as_f64(arg(args, 0)?)?)),
        "trig.unit_point" => {
            let (x, y) = trig::unit_point(as_f64(arg(args, 0)?)?);
            MValue::Points(vec![(x, y)])
        }
        "trig.angle_between" => MValue::Float(trig::angle_between(
            as_f64(arg(args, 0)?)?,
            as_f64(arg(args, 1)?)?,
        )),
        "trig.angle_from_sides" => opt_f64(trig::angle_from_sides(
            as_f64(arg(args, 0)?)?,
            as_f64(arg(args, 1)?)?,
            as_f64(arg(args, 2)?)?,
        )),
        "trig.side_from_angle" => opt_f64(trig::side_from_angle(
            as_f64(arg(args, 0)?)?,
            as_f64(arg(args, 1)?)?,
            as_f64(arg(args, 2)?)?,
        )),
        "trig.triangle_angles" => trig::triangle_angles(
            as_f64(arg(args, 0)?)?,
            as_f64(arg(args, 1)?)?,
            as_f64(arg(args, 2)?)?,
        )
        .map_or(MValue::Null, |(a, b, c)| f64s([a, b, c])),
        "trig.area_heron" => opt_f64(trig::area_heron(
            as_f64(arg(args, 0)?)?,
            as_f64(arg(args, 1)?)?,
            as_f64(arg(args, 2)?)?,
        )),
        "trig.area_sas" => MValue::Float(trig::area_sas(
            as_f64(arg(args, 0)?)?,
            as_f64(arg(args, 1)?)?,
            as_f64(arg(args, 2)?)?,
        )),
        "trig.side_law_of_sines" => opt_f64(trig::side_law_of_sines(
            as_f64(arg(args, 0)?)?,
            as_f64(arg(args, 1)?)?,
            as_f64(arg(args, 2)?)?,
        )),
        "trig.ratios" => {
            let (s, c, t, cs, sec, cot) = trig::ratios(as_f64(arg(args, 0)?)?);
            f64s([
                s,
                c,
                t.unwrap_or(f64::NAN),
                cs.unwrap_or(f64::NAN),
                sec.unwrap_or(f64::NAN),
                cot.unwrap_or(f64::NAN),
            ])
        }
        "trig.pythagorean_holds" => MValue::Bool(trig::pythagorean_holds(
            as_f64(arg(args, 0)?)?,
            as_f64(arg(args, 1)?)?,
        )),
        "trig.angle_sum_holds" => MValue::Bool(trig::angle_sum_holds(
            as_f64(arg(args, 0)?)?,
            as_f64(arg(args, 1)?)?,
            as_f64(arg(args, 2)?)?,
        )),

        // ── complex_analysis ─────────────────────────────────
        "complex_analysis.roots_of_unity" => {
            complexes(complex_analysis::roots_of_unity(as_usize(arg(args, 0)?)?))
        }
        "complex_analysis.roots" => complexes(complex_analysis::roots(
            one_complex(arg(args, 0)?)?,
            as_usize(arg(args, 1)?)?,
        )),
        "complex_analysis.eval_poly" => {
            let coeffs = as_complexes(arg(args, 0)?)?;
            let z = one_complex(arg(args, 1)?)?;
            let w = complex_analysis::eval_poly(&coeffs, z);
            MValue::Complexes(vec![(w.re, w.im)])
        }
        "complex_analysis.mobius" => {
            let cs = as_complexes(arg(args, 0)?)?;
            if cs.len() != 5 {
                return Err(bad("mobius expects 5 complex numbers a,b,c,d,z"));
            }
            complex_analysis::mobius(cs[0], cs[1], cs[2], cs[3], cs[4])
                .map_or(MValue::Null, |z| MValue::Complexes(vec![(z.re, z.im)]))
        }
        "complex_analysis.in_disk" => MValue::Bool(complex_analysis::in_disk(
            one_complex(arg(args, 0)?)?,
            one_complex(arg(args, 1)?)?,
            as_f64(arg(args, 2)?)?,
            as_f64(arg(args, 3)?)?,
        )),
        "complex_analysis.winding_number" => MValue::Int(complex_analysis::winding_number(
            &as_complexes(arg(args, 0)?)?,
            one_complex(arg(args, 1)?)?,
        )),
        "complex_analysis.de_moivre_holds" => MValue::Bool(complex_analysis::de_moivre_holds(
            as_f64(arg(args, 0)?)?,
            as_i64(arg(args, 1)?)?,
            as_f64(arg(args, 2)?)?,
        )),

        // ── real_analysis (data-driven surface only) ─────────
        "real_analysis.is_cauchy_tail" => MValue::Bool(ra::is_cauchy_tail(
            &as_f64s(arg(args, 0)?)?,
            as_usize(arg(args, 1)?)?,
            as_f64(arg(args, 2)?)?,
        )),
        "real_analysis.seq_limit" => opt_f64(ra::seq_limit(
            &as_f64s(arg(args, 0)?)?,
            as_usize(arg(args, 1)?)?,
            as_f64(arg(args, 2)?)?,
        )),
        "real_analysis.ratio_test" => opt_f64(ra::ratio_test(
            &as_f64s(arg(args, 0)?)?,
            as_f64(arg(args, 1)?)?,
        )),
        "real_analysis.sup_inf" => ra::sup_inf(&as_f64s(arg(args, 0)?)?)
            .map_or(MValue::Null, |(sup, inf)| f64s([sup, inf])),

        _ => return Err(EvalError::UnknownOp),
    })
}

fn opt_int(v: Option<i64>) -> MValue {
    v.map_or(MValue::Null, MValue::Int)
}

/// A `Matrix`'s flat row-major store back into nested rows.
fn matrix_value(m: &Matrix) -> MValue {
    MValue::Matrix(m.data.chunks(m.cols.max(1)).map(|ch| ch.to_vec()).collect())
}

fn opt_i64s_vec(v: Option<Vec<i64>>) -> MValue {
    v.map_or(MValue::Null, |xs| MValue::I64s(xs))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(op: &str, args: Vec<MValue>) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(op.len() as u16).to_le_bytes());
        out.extend_from_slice(op.as_bytes());
        out.push(args.len() as u8);
        for a in &args {
            encode_value(&mut out, a);
        }
        out
    }

    fn roundtrip(op: &str, args: Vec<MValue>) -> MValue {
        let (decoded_op, decoded_args) = decode_request(&request(op, args)).unwrap();
        assert_eq!(decoded_op, op);
        let value = eval(&decoded_op, &decoded_args).unwrap();
        let resp = encode_response(&value);
        assert_eq!(resp[0], 1);
        let (v, rest) = decode_value(&resp[1..]).unwrap();
        assert!(rest.is_empty());
        v
    }

    #[test]
    fn gcd_roundtrip() {
        assert_eq!(
            roundtrip(
                "number_theory.gcd",
                vec![MValue::UInt(48), MValue::UInt(18)]
            ),
            MValue::UInt(6)
        );
    }

    #[test]
    fn is_prime_and_factorize() {
        assert_eq!(
            roundtrip("number_theory.is_prime", vec![MValue::UInt(97)]),
            MValue::Bool(true)
        );
        assert_eq!(
            roundtrip("number_theory.factorize", vec![MValue::UInt(360)]),
            MValue::Str("2^3*3^2*5^1".to_string())
        );
    }

    #[test]
    fn combinatorics_exact_u128() {
        // 30! exceeds u64 — the Str channel keeps it exact.
        assert_eq!(
            roundtrip("combinatorics.factorial", vec![MValue::UInt(30)]),
            MValue::Str("265252859812191058636308480000000".to_string())
        );
    }

    #[test]
    fn geometry_area() {
        let poly = MValue::Points(vec![(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0)]);
        assert_eq!(roundtrip("geometry.area", vec![poly]), MValue::Float(12.0));
    }

    #[test]
    fn linear_algebra_solve() {
        let m = MValue::Matrix(vec![vec![2.0, 1.0], vec![1.0, 3.0]]);
        let b = MValue::F64s(vec![1.0, 2.0]);
        assert_eq!(
            roundtrip("linear_algebra.matrix_solve", vec![m, b]),
            MValue::F64s(vec![0.2, 0.6])
        );
    }

    #[test]
    fn trig_and_complex() {
        assert_eq!(
            roundtrip("trig.deg", vec![MValue::Float(180.0)]),
            MValue::Float(std::f64::consts::PI)
        );
        let z = MValue::Complexes(vec![(0.0, 1.0)]);
        let n = MValue::UInt(4);
        match roundtrip("complex_analysis.roots_of_unity", vec![n]) {
            MValue::Complexes(v) => assert_eq!(v.len(), 4),
            other => panic!("unexpected {other:?}"),
        }
        let _ = z;
    }

    #[test]
    fn unknown_op_and_bad_args() {
        let (op, args) = decode_request(&request("nope.nothing", vec![])).unwrap();
        assert!(matches!(eval(&op, &args), Err(EvalError::UnknownOp)));
        let (op, args) =
            decode_request(&request("number_theory.gcd", vec![MValue::Bool(true)])).unwrap();
        assert!(matches!(eval(&op, &args), Err(EvalError::BadArgs(_))));
    }

    #[test]
    fn truncated_request_rejected() {
        assert!(matches!(
            decode_request(&[0x05, 0x00]),
            Err(DecodeError::Truncated)
        ));
    }
}
