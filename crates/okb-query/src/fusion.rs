//! Reciprocal Rank Fusion, used to merge the vector and keyword result lists
//! of a hybrid search without normalising their scores.

use std::collections::HashMap;
use std::hash::Hash;

/// The usual RRF constant.
pub const DEFAULT_K: f32 = 60.0;

/// Fuses ranked lists (best first) into one, best first.
///
/// Each item scores `sum(1 / (k + rank))` over the lists it appears in, with
/// `rank` starting at 1. Ties keep the order in which items were first seen,
/// so the output is deterministic.
pub fn reciprocal_rank_fusion<T>(lists: &[Vec<T>], k: f32) -> Vec<(T, f32)>
where
    T: Clone + Eq + Hash,
{
    let mut scores: HashMap<T, (f32, usize)> = HashMap::new();
    let mut seen = 0usize;
    for list in lists {
        for (rank, item) in list.iter().enumerate() {
            let entry = scores.entry(item.clone()).or_insert_with(|| {
                seen += 1;
                (0.0, seen)
            });
            entry.0 += 1.0 / (k + rank as f32 + 1.0);
        }
    }

    let mut fused: Vec<(T, f32, usize)> = scores
        .into_iter()
        .map(|(item, (score, first_seen))| (item, score, first_seen))
        .collect();
    fused.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.2.cmp(&b.2)));
    fused
        .into_iter()
        .map(|(item, score, _)| (item, score))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn items_in_both_lists_rank_first() {
        let vector = vec!["a", "b", "c"];
        let keyword = vec!["c", "d", "a"];
        let fused = reciprocal_rank_fusion(&[vector, keyword], DEFAULT_K);
        let order: Vec<_> = fused.iter().map(|(item, _)| *item).collect();
        assert_eq!(order, ["a", "c", "b", "d"]);
    }

    #[test]
    fn ties_are_deterministic() {
        let fused = reciprocal_rank_fusion(&[vec!["x"], vec!["y"]], DEFAULT_K);
        assert_eq!(fused[0].0, "x");
        assert_eq!(fused[1].0, "y");
    }

    #[test]
    fn empty_input() {
        let fused = reciprocal_rank_fusion::<u32>(&[], DEFAULT_K);
        assert!(fused.is_empty());
    }
}
