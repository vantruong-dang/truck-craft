//! Fixed-chunk deterministic floating-point reduction.
//!
//! Cross-face sums of `f64` values (signed volumes, areas and audit metrics)
//! must be bit-identical regardless of the number of rayon worker threads.
//! The reduction splits the input into fixed 64-element chunks, sums each
//! chunk sequentially, then merges chunk sums in a fixed binary tree.

/// Fixed reduction chunk size.
pub(crate) const REDUCTION_CHUNK: usize = 64;

/// Sums `values` in fixed 64-element chunks and a fixed binary merge tree.
pub(crate) fn deterministic_sum<I>(values: I) -> f64
where
    I: IntoIterator<Item = f64>,
{
    let mut chunk_sums = Vec::new();
    let mut iter = values.into_iter();
    loop {
        let mut chunk = [0.0_f64; REDUCTION_CHUNK];
        let mut len = 0_usize;
        for slot in &mut chunk {
            match iter.next() {
                Some(value) => {
                    *slot = value;
                    len += 1;
                }
                None => break,
            }
        }
        if len == 0 {
            break;
        }
        let mut sum = 0.0_f64;
        for value in &chunk[..len] {
            sum += *value;
        }
        chunk_sums.push(sum);
        if len < REDUCTION_CHUNK {
            break;
        }
    }
    while chunk_sums.len() > 1 {
        let mut merged = Vec::with_capacity(chunk_sums.len().div_ceil(2));
        let mut index = 0_usize;
        while index < chunk_sums.len() {
            if index + 1 < chunk_sums.len() {
                merged.push(chunk_sums[index] + chunk_sums[index + 1]);
            } else {
                merged.push(chunk_sums[index]);
            }
            index += 2;
        }
        chunk_sums = merged;
    }
    chunk_sums.first().copied().unwrap_or(0.0)
}
