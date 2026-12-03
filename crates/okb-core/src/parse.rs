//! Parsing: raw bytes to a structured [`ParsedDocument`].
//!
//! Parsers are synchronous and must be deterministic: the same bytes and
//! config always produce the same document. They run on a blocking thread
//! with size and time limits, since their input is untrusted.

use serde::{Deserialize, Serialize};

use crate::Result;

/// Per data source. Mirrors Bedrock's `parsingConfiguration`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ParsingConfiguration {
    #[serde(default)]
    pub strategy: ParsingStrategy,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ParsingStrategy {
    /// Built-in Rust parsers.
    #[default]
    Native,
    // Later: External { endpoint }, Llm { model_id }.
}

/// A parsed document: an ordered list of structural elements.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ParsedDocument {
    pub elements: Vec<Element>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Element {
    pub kind: ElementKind,
    pub text: String,
    /// 1-based page number, when the format has pages.
    pub page: Option<u32>,
    /// Titles of the enclosing headings, outermost first.
    pub heading_path: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ElementKind {
    Heading { level: u8 },
    Paragraph,
    ListItem,
    Table,
    Code,
    Image,
}

/// What a parser receives.
#[derive(Debug, Clone, Copy)]
pub struct ParseInput<'a> {
    pub uri: &'a str,
    pub content_type: Option<&'a str>,
    pub bytes: &'a [u8],
}

pub trait Parser: Send + Sync {
    /// Short stable name, part of the config hash (`"native-pdf"`).
    fn name(&self) -> &'static str;

    /// Bumped whenever output for the same input changes, so documents are
    /// re-indexed after a parser upgrade.
    fn version(&self) -> u32;

    /// File extensions handled, lowercase, without the dot.
    fn extensions(&self) -> &'static [&'static str];

    /// MIME types handled.
    fn mime_types(&self) -> &'static [&'static str];

    fn parse(&self, input: ParseInput<'_>) -> Result<ParsedDocument>;
}
