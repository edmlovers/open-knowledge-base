//! Metadata filters, in Bedrock's `RetrievalFilter` JSON shape.
//!
//! ```json
//! { "andAll": [
//!     { "equals": { "key": "team", "value": "search" } },
//!     { "greaterThan": { "key": "year", "value": 2023 } }
//! ] }
//! ```
//!
//! Each vector store adapter translates this tree into its own filter
//! expression and advertises which operators it supports.

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RetrievalFilter {
    Equals(FilterAttribute),
    NotEquals(FilterAttribute),
    GreaterThan(FilterAttribute),
    GreaterThanOrEquals(FilterAttribute),
    LessThan(FilterAttribute),
    LessThanOrEquals(FilterAttribute),
    In(FilterAttribute),
    NotIn(FilterAttribute),
    StartsWith(FilterAttribute),
    StringContains(FilterAttribute),
    ListContains(FilterAttribute),
    AndAll(Vec<RetrievalFilter>),
    OrAll(Vec<RetrievalFilter>),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FilterAttribute {
    pub key: String,
    pub value: Value,
}

/// Leaf operators, used by stores to declare what they support.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum FilterOp {
    Equals,
    NotEquals,
    GreaterThan,
    GreaterThanOrEquals,
    LessThan,
    LessThanOrEquals,
    In,
    NotIn,
    StartsWith,
    StringContains,
    ListContains,
}

impl FilterOp {
    pub const ALL: [FilterOp; 11] = [
        FilterOp::Equals,
        FilterOp::NotEquals,
        FilterOp::GreaterThan,
        FilterOp::GreaterThanOrEquals,
        FilterOp::LessThan,
        FilterOp::LessThanOrEquals,
        FilterOp::In,
        FilterOp::NotIn,
        FilterOp::StartsWith,
        FilterOp::StringContains,
        FilterOp::ListContains,
    ];
}

impl RetrievalFilter {
    /// Calls `f` for every leaf operator in the tree.
    pub fn visit_ops(&self, f: &mut impl FnMut(FilterOp)) {
        use RetrievalFilter as F;
        match self {
            F::Equals(_) => f(FilterOp::Equals),
            F::NotEquals(_) => f(FilterOp::NotEquals),
            F::GreaterThan(_) => f(FilterOp::GreaterThan),
            F::GreaterThanOrEquals(_) => f(FilterOp::GreaterThanOrEquals),
            F::LessThan(_) => f(FilterOp::LessThan),
            F::LessThanOrEquals(_) => f(FilterOp::LessThanOrEquals),
            F::In(_) => f(FilterOp::In),
            F::NotIn(_) => f(FilterOp::NotIn),
            F::StartsWith(_) => f(FilterOp::StartsWith),
            F::StringContains(_) => f(FilterOp::StringContains),
            F::ListContains(_) => f(FilterOp::ListContains),
            F::AndAll(children) | F::OrAll(children) => {
                children.iter().for_each(|c| c.visit_ops(f))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_bedrock_filter_json() {
        let filter: RetrievalFilter = serde_json::from_value(json!({
            "andAll": [
                { "equals": { "key": "team", "value": "search" } },
                { "orAll": [
                    { "greaterThan": { "key": "year", "value": 2023 } },
                    { "in": { "key": "tag", "value": ["a", "b"] } }
                ] }
            ]
        }))
        .expect("valid filter");

        let mut ops = Vec::new();
        filter.visit_ops(&mut |op| ops.push(op));
        assert_eq!(ops, [FilterOp::Equals, FilterOp::GreaterThan, FilterOp::In]);
    }
}
