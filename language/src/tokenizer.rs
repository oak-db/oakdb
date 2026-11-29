//! Splits a text into tokens: at each point, the first of `TOKEN_RULES` that matches.

use crate::error::{Error, ErrorKind};
use crate::symbols::{TOKEN_RULES, Token};
use crate::syntax::{Source, Text};
use regex_automata::dfa::Automaton;
use regex_automata::dfa::dense::DFA;
use regex_automata::{Anchored, Input};
use std::sync::LazyLock;

/// A token, and where it's written.
#[derive(Debug, Clone)]
pub(crate) struct LocatedToken<'t> {
    pub token: Token,
    pub text: Text<'t>,
}

/// Keeps `bytes` 4-byte aligned, as `DFA::from_bytes` needs.
#[repr(C, align(4))]
struct Aligned<B: ?Sized> {
    bytes: B,
}

/// The DFA of all `TOKEN_RULES`, built by `build/`. A match's pattern index is its rule's index.
static TOKEN_DFA_BYTES: &Aligned<[u8]> =
    &Aligned { bytes: *include_bytes!(concat!(env!("OUT_DIR"), "/tokens.dfa")) };

/// Loaded from `TOKEN_DFA_BYTES` on first use, without copying.
static TOKEN_DFA: LazyLock<DFA<&[u32]>> = LazyLock::new(|| {
    DFA::from_bytes(&TOKEN_DFA_BYTES.bytes).expect("the build script wrote a valid DFA").0
});

/// Splits `source` into tokens, dropping whitespace and comments.
///
/// # Errors
/// At the first character no token rule matches, or a string or `/*` comment that isn't closed.
pub(crate) fn tokenize(source: Source<'_>) -> Result<Vec<LocatedToken<'_>>, Error<'_>> {
    let mut tokens = Vec::new();
    let mut cursor = 0;
    while cursor < source.text().len() {
        let token = next(source, cursor)?;
        cursor = token.text.end();
        if token.token != Token::Whitespace && token.token != Token::Comment {
            tokens.push(token);
        }
    }
    Ok(tokens)
}

/// The token of `source` at `cursor`, which is before its end; whitespace and comments included.
///
/// # Errors
/// If nothing matches there. An unclosed string or `/*` comment is `Incomplete`.
pub(crate) fn next(source: Source<'_>, cursor: usize) -> Result<LocatedToken<'_>, Error<'_>> {
    let text = source.text();
    // The character an error is at.
    let first = text[cursor..].chars().next().expect("the cursor is before the end");
    let at = Text::of(source, cursor..cursor + first.len_utf8());
    let input = Input::new(text).range(cursor..).anchored(Anchored::Yes);
    let Some(m) = TOKEN_DFA.try_search_fwd(&input).expect("the DFA never gives up") else {
        return Err(match first {
            '\'' => Error::new(ErrorKind::Incomplete, at, "a string isn't closed".to_string()),
            c => {
                Error::new(ErrorKind::Syntax, at, format!("character '{c}' couldn't be tokenized"))
            }
        });
    };
    let token = TOKEN_RULES[m.pattern().as_usize()].1;
    // An unclosed `/*` matches as `/`.
    if token == Token::Slash && text[m.offset()..].starts_with('*') {
        return Err(Error::new(ErrorKind::Incomplete, at, "a /* comment isn't closed".to_string()));
    }
    Ok(LocatedToken { token, text: Text::of(source, cursor..m.offset()) })
}
