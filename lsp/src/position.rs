//! Where a byte of a text is, as LSP counts it: its line, and its column in UTF-16 code units, both
//! from 0.
//!
//! ```text
//! -- preço
//! SELECT price          the `p` of `price` is byte 17, and line 1, column 7
//! ```

use language::syntax::Text;
use lsp_types::{Position, Range};

/// Goes through a text once, from its start, telling the position of each byte it's asked for.
pub struct Cursor<'a> {
    text: &'a str,
    byte: usize,
    position: Position,
}

impl<'a> Cursor<'a> {
    /// At the start of `text`.
    pub fn new(text: &'a str) -> Self {
        Cursor { text, byte: 0, position: Position::default() }
    }

    /// Moves on to `byte`, and returns its position. It must be at or after where the cursor is,
    /// and on a character's boundary.
    pub fn advance_to(&mut self, byte: usize) -> Position {
        for c in self.text[self.byte..byte].chars() {
            if c == '\n' {
                self.position.line += 1;
                self.position.character = 0;
            } else {
                self.position.character += utf16_len(c);
            }
        }
        self.byte = byte;
        self.position
    }
}

/// Where `text` is in its source.
pub fn range(text: Text) -> Range {
    let mut cursor = Cursor::new(text.source().text());
    Range { start: cursor.advance_to(text.start()), end: cursor.advance_to(text.end()) }
}

/// The byte of `text` at `position`: the end of its line where it's past it, and `None` where the
/// line is past the text.
pub fn offset(text: &str, position: Position) -> Option<usize> {
    let line = usize::try_from(position.line).ok()?;
    let start = match line {
        0 => 0,
        _ => text.match_indices('\n').nth(line - 1)?.0 + 1,
    };
    let mut column = 0;
    for (i, c) in text[start..].char_indices() {
        if column >= position.character || c == '\n' {
            return Some(start + i);
        }
        column += utf16_len(c);
    }
    Some(text.len())
}

/// How many UTF-16 code units `c` is.
fn utf16_len(c: char) -> u32 {
    u32::try_from(c.len_utf16()).expect("1 or 2")
}
