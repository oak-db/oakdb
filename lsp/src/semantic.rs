//! A file's highlights (see `language::highlight`) as LSP semantic tokens, which an editor colors
//! by their type and modifiers, as its theme or settings say.
//!
//! The standard types are used where one fits, so any theme colors them; `table`, `column` and
//! `unit` are the language's own, which an editor colors as the types they're declared a kind of
//! (see the extension's `package.json`), unless its settings say otherwise.

use language::highlight::{Class, Highlight};
use lsp_types::{SemanticToken, SemanticTokenModifier, SemanticTokenType, SemanticTokensLegend};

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

/// The semantic tokens of `text`, a file's: one per line of each highlight, as an editor takes
/// them, each placed relative to the one before.
pub fn tokens(text: &str) -> Vec<SemanticToken> {
    let mut tokens = Vec::new();
    let mut cursor = Cursor { text, byte: 0, line: 0, column: 0 };
    let (mut line, mut column) = (0, 0);
    for highlight in language::highlight::highlight(text) {
        let Highlight { text: written, class, declaration, documentation } = highlight;
        let token_type =
            CLASSES.iter().position(|&c| c == class).expect("every class is in CLASSES");
        let modifiers = if declaration { DECLARATION } else { 0 }
            | if documentation { DOCUMENTATION } else { 0 };
        let mut start = written.start();
        for piece in written.as_str().split('\n') {
            cursor.advance_to(start);
            start += piece.len() + 1;
            let length = utf16_len(piece.strip_suffix('\r').unwrap_or(piece));
            if length == 0 {
                continue;
            }
            let delta_start =
                if cursor.line == line { cursor.column - column } else { cursor.column };
            tokens.push(SemanticToken {
                delta_line: cursor.line - line,
                delta_start,
                length,
                token_type: u32::try_from(token_type).expect("a dozen types"),
                token_modifiers_bitset: modifiers,
            });
            (line, column) = (cursor.line, cursor.column);
        }
    }
    tokens
}

/// How many UTF-16 code units `text` is, as LSP counts a line's columns.
pub(crate) fn utf16_len(text: &str) -> u32 {
    u32::try_from(text.encode_utf16().count()).unwrap_or(u32::MAX)
}

/// A place in a text, by its byte and as LSP counts it: its line, and its column in UTF-16 code
/// units.
struct Cursor<'a> {
    text: &'a str,
    byte: usize,
    line: u32,
    column: u32,
}

impl Cursor<'_> {
    /// Moves on to `byte`, which is at or after where it is, and on a character's boundary.
    fn advance_to(&mut self, byte: usize) {
        for c in self.text[self.byte..byte].chars() {
            if c == '\n' {
                self.line += 1;
                self.column = 0;
            } else {
                self.column += u32::try_from(c.len_utf16()).expect("1 or 2");
            }
        }
        self.byte = byte;
    }
}
