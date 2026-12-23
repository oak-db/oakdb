//! What can go wrong in a statement or a file: an `Error` says what's wrong and points at where it's
//! written.

use crate::syntax::{Source, Text};
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    /// The text isn't valid grammar.
    Syntax,
    /// The text ends abruptly: a syntax error that more text could fix.
    Incomplete,
    /// A table that doesn't exist.
    TableNotFound,
    /// A table that already exists.
    TableAlreadyExists,
    /// A function that doesn't exist.
    FunctionNotFound,
    /// A function that already exists.
    FunctionAlreadyExists,
    /// A name that isn't one of the table's columns.
    ColumnNotFound,
    /// An `INSERT`'s columns or values that don't match the table's columns.
    ColumnMismatch,
    /// A value of an unexpected type.
    TypeMismatch,
    /// A value outside the range its type can hold.
    OutOfRange,
    /// A `NULL` for a column that isn't nullable.
    ColumnNotNullable,
    /// Anything else that can't run as written (e.g. an aggregate in a `WHERE`).
    Invalid,
}

/// What went wrong, the part of a text at fault, if it's written, and labels on parts
/// that explain why.
#[derive(Debug, Clone)]
pub struct Error<'t> {
    pub kind: ErrorKind,
    pub message: String,
    /// `None` for what isn't written (e.g. direct insert).
    pub text: Option<Text<'t>>,
    pub labels: Vec<Label<'t>>,
}

/// A part of a text that explains an error, with a note.
#[derive(Debug, Clone)]
pub struct Label<'t> {
    pub text: Text<'t>,
    pub note: String,
}

impl<'t> Error<'t> {
    pub fn new(kind: ErrorKind, text: impl Into<Option<Text<'t>>>, message: String) -> Self {
        Error { kind, message, text: text.into(), labels: Vec::new() }
    }

    /// This error, with `text` labelled with `note`.
    #[must_use]
    pub fn add_label(mut self, text: Text<'t>, note: impl Into<String>) -> Self {
        self.labels.push(Label { text, note: note.into() });
        self
    }
}

/// Shows the message, where the error is, then each line its marks are on: `^` under the part
/// at fault, and `-` under each label, with its note.
impl fmt::Display for Error<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)?;
        if let Some(text) = self.text {
            let (line, column) = position(text);
            write!(f, " ({}line {line}, column {column})", file_prefix(text.source()))?;
        }
        let error = self.text.iter().map(|&text| Mark { text, symbol: '^', note: "" });
        let labels = self.labels.iter().map(|label| Mark {
            text: label.text,
            symbol: '-',
            note: &label.note,
        });
        let marks: Vec<Mark> = error.chain(labels).collect();

        // Each line a mark is on, once, in the order of its first mark: the error's first.
        let mut starts = Vec::new();
        for start in marks.iter().map(Mark::line) {
            if !starts.contains(&start) {
                starts.push(start);
            }
        }
        if !starts.is_empty() {
            f.write_str(":")?;
        }
        for (source, start) in starts {
            let on: Vec<Mark> =
                marks.iter().copied().filter(|mark| mark.line() == (source, start)).collect();
            write!(f, "\n\n")?;
            // A line with only labels gets its own `line N:` header.
            if !on.iter().any(|mark| mark.symbol == '^') {
                let number = line_number(source.text(), start);
                writeln!(f, "{}line {number}:", file_prefix(source))?;
            }
            write_line(f, source.text(), start, &on)?;
        }
        Ok(())
    }
}

impl std::error::Error for Error<'_> {}

/// A mark under a part of a text: `^` or `-`, and the note under it, if it has one.
#[derive(Clone, Copy)]
struct Mark<'a> {
    text: Text<'a>,
    symbol: char,
    note: &'a str,
}

impl<'a> Mark<'a> {
    /// Its text's source, and where in it the line starts.
    fn line(&self) -> (Source<'a>, usize) {
        let source = self.text.source();
        (source, line_start(source.text(), self.text.start()))
    }
}

/// Draws the line of `text` that starts at `start`, the `marks` under it, then their notes.
fn write_line(f: &mut fmt::Formatter<'_>, text: &str, start: usize, marks: &[Mark]) -> fmt::Result {
    let end = text[start..].find('\n').map_or(text.len(), |i| start + i);
    let line = text[start..end].trim_end_matches('\r');
    // The column of byte `at`, in characters: marks go by character.
    let column = |at: usize| text[start..at.min(end)].chars().count();
    // Spaces under the line, but tabs under tabs, so marks line up however wide tabs show.
    let blanks = || line.chars().map(|c| if c == '\t' { c } else { ' ' });

    writeln!(f, "{line}")?;

    // Each mark's symbol under its text, at least one wide (for a mark at the end of the text).
    let mut under: Vec<char> = blanks().collect();
    for mark in marks {
        let from = column(mark.text.start());
        let to = column(mark.text.end()).max(from + 1);
        under.resize(under.len().max(to), ' ');
        under[from..to].fill(mark.symbol);
    }
    write!(f, "{}", String::from_iter(under).trim_end())?;

    // Each note starts under its mark, on the first row where it doesn't run into the one before.
    let mut notes: Vec<&Mark> = marks.iter().filter(|mark| !mark.note.is_empty()).collect();
    notes.sort_by_key(|mark| mark.text.start());
    let mut rows: Vec<Vec<char>> = Vec::new();
    for mark in notes {
        let at = column(mark.text.start());
        let i = rows.iter().position(|row| row.len() < at).unwrap_or_else(|| {
            rows.push(Vec::new());
            rows.len() - 1
        });
        let row = &mut rows[i];
        row.extend(blanks().skip(row.len()).take(at - row.len()));
        row.extend(mark.note.chars());
    }
    for row in rows {
        write!(f, "\n{}", String::from_iter(row))?;
    }
    Ok(())
}

/// The line and column `text` starts at in its text, both from 1, the column in characters.
fn position(text: Text) -> (usize, usize) {
    let (whole, at) = (text.source().text(), text.start());
    let start = line_start(whole, at);
    (line_number(whole, start), whole[start..at].chars().count() + 1)
}

/// `source`'s file's name, to say before a line of it.
fn file_prefix(source: Source) -> String {
    match source {
        Source::File { name, .. } => format!("{name}, "),
        Source::Input(_) => String::new(),
    }
}

/// Where the line of `text` that `at` is on starts.
fn line_start(text: &str, at: usize) -> usize {
    text[..at].rfind('\n').map_or(0, |i| i + 1)
}

/// The number, from 1, of the line of `text` that starts at `start`.
fn line_number(text: &str, start: usize) -> usize {
    text[..start].matches('\n').count() + 1
}
