//! A file's highlights (see `language::highlight`) as LSP semantic tokens, which an editor colors
//! by their type and modifiers, as its theme or settings say.
//!
//! The standard types are used where one fits, so any theme colors them; `table`, `column` and
//! `unit` are the language's own, which an editor colors as the types they're declared a kind of
//! (see the extension's `package.json`), unless its settings say otherwise.

use crate::position::Cursor;
use language::highlight::{Class, Highlight};
use lsp_types::{
    Position, SemanticToken, SemanticTokenModifier, SemanticTokenType, SemanticTokensLegend,
};

/// Every class of highlight, in the order of the legend's types: a token's type is its class's
/// place here.
const CLASSES: [Class; 12] = [
    Class::Keyword,
    Class::Type,
    Class::Unit,
    Class::Number,
    Class::String,
    Class::Comment,
    Class::Operator,
    Class::Function,
    Class::Parameter,
    Class::TypeVariable,
    Class::Table,
    Class::Column,
];

/// The modifier of a name where it's declared, the legend's first: its bit is 1.
const DECLARATION: u32 = 1;

/// The modifier of a doc comment, the legend's second: its bit is 2.
const DOCUMENTATION: u32 = 2;

/// What the tokens' types and modifiers are called, by their numbers.
pub fn legend() -> SemanticTokensLegend {
    SemanticTokensLegend {
        token_types: CLASSES.iter().map(|&class| token_type(class)).collect(),
        token_modifiers: vec![
            SemanticTokenModifier::DECLARATION,
            SemanticTokenModifier::DOCUMENTATION,
        ],
    }
}

/// The type of a token of `class`.
fn token_type(class: Class) -> SemanticTokenType {
    match class {
        Class::Keyword => SemanticTokenType::KEYWORD,
        Class::Type => SemanticTokenType::TYPE,
        Class::Unit => SemanticTokenType::new("unit"),
        Class::Number => SemanticTokenType::NUMBER,
        Class::String => SemanticTokenType::STRING,
        Class::Comment => SemanticTokenType::COMMENT,
        Class::Operator => SemanticTokenType::OPERATOR,
        Class::Function => SemanticTokenType::FUNCTION,
        Class::Parameter => SemanticTokenType::PARAMETER,
        Class::TypeVariable => SemanticTokenType::TYPE_PARAMETER,
        Class::Table => SemanticTokenType::new("table"),
        Class::Column => SemanticTokenType::new("column"),
    }
}

/// The type's number of a token of `class`: its place in the legend.
fn type_number(class: Class) -> u32 {
    let number = CLASSES.iter().position(|&c| c == class).expect("every class is in CLASSES");
    u32::try_from(number).expect("a dozen types")
}

/// The bits of `highlight`'s modifiers.
fn modifiers(highlight: &Highlight) -> u32 {
    let mut modifiers = 0;
    if highlight.declaration {
        modifiers |= DECLARATION;
    }
    if highlight.documentation {
        modifiers |= DOCUMENTATION;
    }
    modifiers
}

/// The semantic tokens of `text`, a file's: one per line of each highlight, as an editor takes
/// them, each placed relative to the one before.
///
/// ```text
/// SELECT price               line   column   length   type
/// FROM trades      SELECT    +0     0        6        keyword
///                  price     +0     +7       5        column
///                  FROM      +1     0        4        keyword
///                  trades    +0     +5       6        table
/// ```
pub fn tokens(text: &str) -> Vec<SemanticToken> {
    let mut tokens = Vec::new();
    let mut cursor = Cursor::new(text);
    let mut previous = Position::default();
    for highlight in language::highlight::highlight(text) {
        let mut line_start = highlight.text.start();
        for line in highlight.text.as_str().split('\n') {
            let written = line.strip_suffix('\r').unwrap_or(line);
            let start = cursor.advance_to(line_start);
            let end = cursor.advance_to(line_start + written.len());
            line_start += line.len() + 1;
            if start == end {
                continue;
            }
            let same_line = start.line == previous.line;
            let from_column = if same_line { previous.character } else { 0 };
            tokens.push(SemanticToken {
                delta_line: start.line - previous.line,
                delta_start: start.character - from_column,
                length: end.character - start.character,
                token_type: type_number(highlight.class),
                token_modifiers_bitset: modifiers(&highlight),
            });
            previous = start;
        }
    }
    tokens
}
