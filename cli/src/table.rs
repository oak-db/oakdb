//! Drawing a result set as a table.

use api::engine::v1::column::Values;
use api::engine::v1::{Batch, Column};
use language::types::DataType;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

/// A result's column, as its header shows it.
pub struct Header {
    pub name: String,
    /// The type to show its values as, if their encoding doesn't say: a `TIME`, as dates, a
    /// `DURATION`, with its units, or a `UUID`.
    pub shown_as: Option<DataType>,
}

/// A result set's text, as boxes:
///
/// ```text
/// ┌─────────────────────┬──────┐
/// │ ts                  │ open │
/// ├─────────────────────┼──────┤
/// │ 2026-10-09 14:30:00 │  1.5 │
/// └─────────────────────┴──────┘
/// ```
///
/// Numbers are right-aligned, everything else left-aligned. If the table is wider than `width`, the
/// terminal's, its widest columns are narrowed until it fits, and their text wrapped onto more
/// lines, at spaces where it can be; `None` leaves it as wide as its text.
pub fn render(headers: &[Header], batches: &[Batch], width: Option<usize>) -> String {
    let header: Vec<Cell> =
        headers.iter().map(|header| Cell { text: header.name.clone(), right: false }).collect();
    let mut body: Vec<Vec<Cell>> = Vec::new();
    for batch in batches {
        for row in 0..rows(batch) {
            let cells = batch
                .columns
                .iter()
                .zip(headers)
                .map(|(values, header)| Cell::new(values, row, header.shown_as));
            body.push(cells.collect());
        }
    }

    let mut widths: Vec<usize> = header.iter().map(Cell::width).collect();
    let mut words: Vec<usize> = header.iter().map(Cell::longest_word).collect();
    for row in &body {
        for ((width, word), cell) in widths.iter_mut().zip(&mut words).zip(row) {
            *width = (*width).max(cell.width());
            *word = (*word).max(cell.longest_word());
        }
    }
    if let Some(width) = width {
        fit(&mut widths, &words, width);
    }

    let mut out = rule(&widths, '┌', '┬', '┐');
    out += &line(&widths, &header);
    out += &rule(&widths, '├', '┼', '┤');
    for row in &body {
        out += &line(&widths, row);
    }
    out += &rule(&widths, '└', '┴', '┘');
    out
}

struct Cell {
    text: String,
    right: bool,
}

/// How many rows `batch` has: as many as each of its columns has values.
fn rows(batch: &Batch) -> usize {
    let Some(column) = batch.columns.first() else {
        return 0;
    };
    match &column.values {
        Some(Values::F64s(c)) => c.values.len(),
        Some(Values::F32s(c)) => c.values.len(),
        Some(Values::I32s(c)) => c.values.len(),
        Some(Values::U32s(c)) => c.values.len(),
        Some(Values::I64s(c)) => c.values.len(),
        Some(Values::U64s(c)) => c.values.len(),
        Some(Values::Bools(c)) => c.values.len(),
        Some(Values::Strings(c)) => c.values.len(),
        Some(Values::Bytes(c)) => c.values.len(),
        None => 0,
    }
}

impl Cell {
    /// The `row`-th value of `column`, `shown_as` its header's type.
    fn new(column: &Column, row: usize, shown_as: Option<DataType>) -> Self {
        let is_null =
            u32::try_from(row).is_ok_and(|row| column.null_rows.binary_search(&row).is_ok());
        let (text, right) = match &column.values {
            _ if is_null => ("null".to_string(), false),
            // `{:?}` so that a float prints as `1.0`, distinguishing it from an integer's `1`.
            Some(Values::F64s(c)) => (format!("{:?}", c.values[row]), true),
            Some(Values::F32s(c)) => (format!("{:?}", c.values[row]), true),
            Some(Values::I32s(c)) => (c.values[row].to_string(), true),
            Some(Values::U32s(c)) => (c.values[row].to_string(), true),
            Some(Values::I64s(c)) if shown_as == Some(DataType::Duration) => {
                (language::duration::format(c.values[row]), true)
            }
            Some(Values::I64s(c)) => (c.values[row].to_string(), true),
            Some(Values::U64s(c)) if let Some(DataType::Time(unit)) = shown_as => {
                (language::time::format(c.values[row], unit), false)
            }
            Some(Values::U64s(c)) => (c.values[row].to_string(), true),
            Some(Values::Bools(c)) => (c.values[row].to_string(), false),
            Some(Values::Strings(c)) => (c.values[row].clone(), false),
            Some(Values::Bytes(c))
                if shown_as == Some(DataType::Uuid)
                    && let Ok(uuid) = c.values[row].as_slice().try_into() =>
            {
                (language::uuid::format(u128::from_be_bytes(uuid)), false)
            }
            // Its size, not its bytes, which aren't text.
            Some(Values::Bytes(c)) => (format!("<blob {}>", size(c.values[row].len())), false),
            None => (String::new(), false),
        };
        Cell { text, right }
    }

    /// Columns on a terminal, which is two for a wide character like `日`.
    fn width(&self) -> usize {
        self.text.width()
    }

    /// The width of its widest word, which wrapping it at spaces can't narrow.
    fn longest_word(&self) -> usize {
        self.text.split([' ', '\n']).map(UnicodeWidthStr::width).max().unwrap_or(0)
    }
}

/// Narrows `widths`, the columns', so a table of them is no wider than `width`, if it can be with a
/// column of each. Each column keeps its widest word of `words`, so it's wrapped only at spaces, and
/// shares what's left in proportion to how much more it needs. If even those words don't fit, the
/// widest columns are narrowed to the same width instead, breaking words, and the narrower left as
/// they are.
fn fit(widths: &mut [usize], words: &[usize], width: usize) {
    // Each column has a space either side of it, and a border after it, as the first has before.
    let borders = 3 * widths.len() + 1;
    let Some(room) = width.checked_sub(borders).filter(|&room| room >= widths.len()) else {
        return;
    };
    if widths.iter().sum::<usize>() <= room {
        return;
    }
    let least: Vec<usize> = widths.iter().zip(words).map(|(&w, &word)| w.min(word)).collect();
    let needed: usize = least.iter().sum();
    if needed <= room {
        let more: usize = widths.iter().zip(&least).map(|(w, least)| w - least).sum();
        let left = room - needed;
        for (width, least) in widths.iter_mut().zip(least) {
            // Rounded down, so the table is at most `room` wide, and `more` is more than `left`.
            *width = least + (*width - least) * left / more;
        }
        return;
    }
    // The columns narrower than an even share of what's left keep their width, and leave the rest
    // to the others, so the share grows until no column narrower than it is left.
    let mut sorted = widths.to_vec();
    sorted.sort_unstable();
    let (mut left, mut wide) = (room, sorted.len());
    for &narrow in &sorted {
        if narrow * wide > left {
            break;
        }
        left -= narrow;
        wide -= 1;
    }
    let share = left / wide;
    let mut extra = left % wide;
    for width in widths.iter_mut().filter(|width| **width > share) {
        // What doesn't divide evenly goes to the first, a column each.
        *width = share + usize::from(extra > 0);
        extra = extra.saturating_sub(1);
    }
}

/// `text` as lines no wider than `width`, broken at spaces, or inside a word wider than it.
fn wrap(text: &str, width: usize) -> Vec<String> {
    let mut lines = Vec::new();
    for paragraph in text.split('\n') {
        let mut line = String::new();
        for word in paragraph.split(' ') {
            let gap = usize::from(!line.is_empty());
            if line.width() + gap + word.width() <= width {
                if gap == 1 {
                    line.push(' ');
                }
                line.push_str(word);
                continue;
            }
            if !line.is_empty() {
                lines.push(std::mem::take(&mut line));
            }
            for c in word.chars() {
                if line.width() + c.width().unwrap_or(0) > width {
                    lines.push(std::mem::take(&mut line));
                }
                line.push(c);
            }
        }
        lines.push(line);
    }
    lines
}

/// A horizontal border: `left`, then each column's width in `─`, joined by `join`.
fn rule(widths: &[usize], left: char, join: char, right: char) -> String {
    let segments: Vec<String> = widths.iter().map(|width| "─".repeat(width + 2)).collect();
    format!("{left}{}{right}\n", segments.join(&join.to_string()))
}

/// One row of cells, each wrapped to its column's width and padded to it, on as many lines as its
/// tallest cell needs. The padding is built by hand: `format!`'s counts characters, not terminal
/// columns.
fn line(widths: &[usize], cells: &[Cell]) -> String {
    let wrapped: Vec<Vec<String>> =
        widths.iter().zip(cells).map(|(&width, cell)| wrap(&cell.text, width)).collect();
    let height = wrapped.iter().map(Vec::len).max().unwrap_or(1);
    let mut out = String::new();
    for i in 0..height {
        let padded: Vec<String> = widths
            .iter()
            .zip(cells)
            .zip(&wrapped)
            .map(|((&width, cell), lines)| {
                let text = lines.get(i).map_or("", String::as_str);
                let pad = " ".repeat(width.saturating_sub(text.width()));
                if cell.right { format!(" {pad}{text} ") } else { format!(" {text}{pad} ") }
            })
            .collect();
        out += "│";
        out += &padded.join("│");
        out += "│\n";
    }
    out
}

/// `bytes` as a size to read: `12 B`, `48.2 KB`, `3.1 MB`.
fn size(bytes: usize) -> String {
    if bytes < 1_000 {
        return format!("{bytes} B");
    }
    #[allow(clippy::cast_precision_loss)] // A size to read, rounded anyway.
    let mut size = bytes as f64;
    // The unit is chosen after rounding, so 999 960 bytes is `1.0 MB`, not `1000.0 KB`.
    for unit in ["KB", "MB"] {
        size /= 1e3;
        if (size * 10.0).round() < 10_000.0 {
            return format!("{size:.1} {unit}");
        }
    }
    format!("{:.1} GB", size / 1e3)
}
