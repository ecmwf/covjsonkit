//! Native helper for `covjsonkit.stream`: separator insertion for orjson's compact float output.
//!
//! `insert_separators(buf, bracket_suffix=None)` is a single-pass equivalent of
//! `buf.replace(b",", b", ")` followed, when a suffix is given, by `.replace(b"]", suffix)`.  It never
//! formats a float: the digits are whatever orjson produced.

use pyo3::exceptions::PyOverflowError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// Inputs at least this long are scanned and copied with the GIL released; for shorter ones the cost
/// of releasing and re-acquiring it outweighs the copy.
const DETACH_THRESHOLD: usize = 64 * 1024;

const LOW: u64 = 0x0101_0101_0101_0101;
const LOW7: u64 = 0x7f7f_7f7f_7f7f_7f7f;
const HIGH: u64 = 0x8080_8080_8080_8080;

/// The high bit of each byte of the result is set iff that byte of `v` is zero (exact: no false positives).
#[inline(always)]
fn zero_bytes(v: u64) -> u64 {
    !(((v & LOW7) + LOW7) | v) & HIGH
}

#[inline(always)]
fn word(chunk: &[u8]) -> u64 {
    u64::from_le_bytes(chunk.try_into().expect("chunks of 8"))
}

/// Number of bytes of `buf` equal to `a`.
fn count_byte(buf: &[u8], a: u8) -> usize {
    let pa = LOW * u64::from(a);
    let mut n = 0;
    let mut chunks = buf.chunks_exact(8);
    for chunk in &mut chunks {
        n += zero_bytes(word(chunk) ^ pa).count_ones() as usize;
    }
    n + chunks.remainder().iter().filter(|&&x| x == a).count()
}

/// One bit per byte (bit `k` for byte `k`, little-endian) of a mask whose bytes are 0 or 0x80.
#[inline(always)]
fn pack(m: u64) -> u64 {
    ((m >> 7).wrapping_mul(0x0102_0408_1020_4080)) >> 56
}

/// Call `f(position)` for every byte of `buf` equal to `a` (or, if `TWO`, to `b`), in increasing order.
///
/// SWAR byte comparison (8 bytes at a time), gathered into one 64-bit mask per 64 bytes so that the
/// stretches of digits between the separators are skipped with few unpredictable branches.
#[inline(always)]
fn for_each_match<const TWO: bool>(buf: &[u8], a: u8, b: u8, mut f: impl FnMut(usize)) {
    let (pa, pb) = (LOW * u64::from(a), LOW * u64::from(b));
    let hits = |v: u64| {
        if TWO {
            zero_bytes(v ^ pa) | zero_bytes(v ^ pb)
        } else {
            zero_bytes(v ^ pa)
        }
    };
    let mut blocks = buf.chunks_exact(64);
    let mut base = 0;
    for block in &mut blocks {
        let mut m = 0u64;
        for (k, chunk) in block.chunks_exact(8).enumerate() {
            m |= pack(hits(word(chunk))) << (8 * k);
        }
        while m != 0 {
            f(base + m.trailing_zeros() as usize);
            m &= m - 1;
        }
        base += 64;
    }
    for (k, &x) in blocks.remainder().iter().enumerate() {
        if x == a || (TWO && x == b) {
            f(base + k);
        }
    }
}

/// Length of the output for `buf`: every `,` grows by one byte, every `]` is replaced by `suffix_len`.
/// `None` if it does not fit in a `usize`.
fn output_len(buf: &[u8], suffix: Option<&[u8]>) -> Option<usize> {
    let commas = count_byte(buf, b',');
    match suffix {
        None => buf.len().checked_add(commas),
        Some(s) => {
            let brackets = count_byte(buf, b']');
            // each bracket (1 byte) becomes `s.len()` bytes; `brackets <= buf.len()`, so the
            // subtraction cannot underflow once the products are added
            buf.len()
                .checked_add(commas)?
                .checked_add(brackets.checked_mul(s.len())?)?
                .checked_sub(brackets)
        }
    }
}

/// Width of the block copied at once for the short stretches between separators.
const BLOCK: usize = 32;

/// Copy `buf[i..i + n]` to `out[o..o + n]`.  Short stretches are copied as one fixed-size block (the bytes
/// of the block past `n` are garbage that the caller overwrites next), which is much cheaper than a
/// `memcpy` of variable length.
#[inline(always)]
fn copy_stretch(buf: &[u8], i: usize, n: usize, out: &mut [u8], o: usize) {
    if n <= BLOCK && i + BLOCK <= buf.len() && o + BLOCK <= out.len() {
        out[o..o + BLOCK].copy_from_slice(&buf[i..i + BLOCK]);
    } else {
        out[o..o + n].copy_from_slice(&buf[i..i + n]);
    }
}

/// Fill `out` (exactly `output_len(buf, suffix)` bytes) in one pass.  The bytes of `suffix` are copied as
/// they are and never looked at again, like the replacement text of `bytes.replace`.
fn fill(buf: &[u8], suffix: Option<&[u8]>, out: &mut [u8]) {
    let mut o = 0; // write position in `out`
    let mut i = 0; // start of the not yet copied part of `buf`
    let mut handle = |p: usize| {
        let n = p - i;
        copy_stretch(buf, i, n, out, o);
        o += n;
        match suffix {
            Some(s) if buf[p] == b']' => {
                out[o..o + s.len()].copy_from_slice(s);
                o += s.len();
            }
            _ => {
                out[o] = b',';
                out[o + 1] = b' ';
                o += 2;
            }
        }
        i = p + 1;
    };
    if suffix.is_some() {
        for_each_match::<true>(buf, b',', b']', &mut handle);
    } else {
        for_each_match::<false>(buf, b',', b',', &mut handle);
    }
    let n = buf.len() - i;
    out[o..o + n].copy_from_slice(&buf[i..]);
    o += n;
    debug_assert_eq!(o, out.len());
}

/// `buf` with every `,` replaced by `, ` and, if `bracket_suffix` is given, every `]` replaced by
/// `bracket_suffix`; all other bytes unchanged.  Equal to
/// `buf.replace(b",", b", ")` (then `.replace(b"]", bracket_suffix)`) for every `buf`.
#[pyfunction]
#[pyo3(signature = (buf, bracket_suffix=None))]
fn insert_separators<'py>(
    py: Python<'py>,
    buf: &[u8],
    bracket_suffix: Option<&[u8]>,
) -> PyResult<Bound<'py, PyBytes>> {
    let large = buf.len() >= DETACH_THRESHOLD;
    let len = if large {
        py.detach(|| output_len(buf, bracket_suffix))
    } else {
        output_len(buf, bracket_suffix)
    }
    .ok_or_else(|| PyOverflowError::new_err("output too large"))?;
    PyBytes::new_with(py, len, |out| {
        if large {
            py.detach(|| fill(buf, bracket_suffix, out));
        } else {
            fill(buf, bracket_suffix, out);
        }
        Ok(())
    })
}

#[pymodule]
fn _rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(insert_separators, m)?)?;
    Ok(())
}
