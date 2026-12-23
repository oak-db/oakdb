//! The LR(1) parser: turns a text's tokens into syntax trees.

use crate::error::{Error, ErrorKind};
use crate::symbols::{NAME_KEYWORDS, NonTerminal, TOKEN_RULES, Token};
use crate::syntax::{Source, Text};
use crate::tokenizer::LocatedToken;
use strum::IntoEnumIterator;

/// How deep a value may nest. Deeper could overflow the stack, as later steps recurse.
pub(crate) const MAX_DEPTH: usize = 256;

/// A syntax tree of a part of the text, built from the reductions the parser takes.
#[derive(Debug)]
pub(crate) enum SyntaxTree<'t> {
    Leaf(LocatedToken<'t>),
    Node(NonTerminal, Vec<SyntaxTree<'t>>),
}

impl<'t> SyntaxTree<'t> {
    /// From its first token to its last; `None` for an empty clause.
    pub(crate) fn text(&self) -> Option<Text<'t>> {
        Some(self.first_token()?.text.to(self.last_token()?.text))
    }

    pub(crate) fn first_token(&self) -> Option<&LocatedToken<'t>> {
        match self {
            SyntaxTree::Leaf(token) => Some(token),
            SyntaxTree::Node(_, children) => children.iter().find_map(SyntaxTree::first_token),
        }
    }

    fn last_token(&self) -> Option<&LocatedToken<'t>> {
        match self {
            SyntaxTree::Leaf(token) => Some(token),
            SyntaxTree::Node(_, children) => children.iter().rev().find_map(SyntaxTree::last_token),
        }
    }
}

/// Parses the next statement or declaration from `tokens[*at..]`, and moves `at` past it; `None`
/// when no tokens are left.
///
/// # Errors
/// At the first token that doesn't fit; `at` is left there.
pub(crate) fn parse_next<'t>(
    source: Source<'t>,
    tokens: &[LocatedToken<'t>],
    at: &mut usize,
) -> Option<Result<SyntaxTree<'t>, Error<'t>>> {
    if *at >= tokens.len() {
        return None;
    }
    let end = tokens.last().map_or(0, |token| token.text.end());
    let eof = LocatedToken { token: Token::Eof, text: Text::of(source, end..end) };

    let mut state_stack: Vec<StateId> = vec![0];
    let mut tree_stack: Vec<SyntaxTree<'t>> = Vec::new();
    // Once set, the part is complete: read the end of the text from here on.
    let mut ending = false;

    loop {
        let state = usize::from(*state_stack.last().unwrap());
        let lookahead = if ending { &eof } else { tokens.get(*at).unwrap_or(&eof) };

        match ACTIONS[state][lookahead.token as usize] {
            Some(Action::Shift(next_state)) => {
                // The stack grows by one state per level of nesting.
                if state_stack.len() > MAX_DEPTH {
                    return Some(Err(Error::new(
                        ErrorKind::Syntax,
                        lookahead.text,
                        format!("it's nested too deeply: past {MAX_DEPTH}"),
                    )));
                }
                state_stack.push(next_state);
                tree_stack.push(SyntaxTree::Leaf(lookahead.clone()));
                *at += 1;
            }
            // Pops the production's right-hand side off both stacks and pushes its left-hand side.
            Some(Action::Reduce(production)) => {
                let (lhs, rhs_len) = PRODUCTIONS[usize::from(production)];
                state_stack.truncate(state_stack.len() - rhs_len);

                let mut children = tree_stack.split_off(tree_stack.len() - rhs_len);
                // A rule that repeats itself on the left is spliced into its parent rather than
                // nested:
                // - a list, `ExprList ::= ExprList , Expr`, so `a, b, c` is one node;
                // - a chain of operators, `Sum ::= Sum + Product`, so `a + b + c` is one node.
                // Nested, a long list would be a deep tree, and dropping it could overflow the
                // stack.
                if let Some(SyntaxTree::Node(first, items)) = children.first_mut()
                    && *first == lhs
                {
                    let mut items = std::mem::take(items);
                    items.extend(children.drain(1..));
                    children = items;
                }
                tree_stack.push(SyntaxTree::Node(lhs, children));
                let top = usize::from(*state_stack.last().unwrap());
                state_stack.push(
                    GOTOS[top][lhs as usize]
                        .expect("the GOTO table has every state a reduction returns to"),
                );
            }
            Some(Action::Accept) => return Some(Ok(tree_stack.pop().unwrap())),
            // Complete without this token: end here, and the token starts the next part. The
            // table is canonical LR(1), so any action at the end of the text leads to Accept.
            None if ACTIONS[state][Token::Eof as usize].is_some() => ending = true,
            None => {
                let (kind, unexpected) = match lookahead.token {
                    Token::Eof => (ErrorKind::Incomplete, "unexpected end of the text".to_string()),
                    _ => (ErrorKind::Syntax, format!("unexpected '{}'", lookahead.text)),
                };
                return Some(Err(Error::new(
                    kind,
                    lookahead.text,
                    format!("{unexpected}, expected {}", expected(state)),
                )));
            }
        }
    }
}

/// Lists the tokens that can come next in `state`, for an error message.
///
/// Keywords and symbols are shown as written. Other tokens are described, such as `a name`.
/// When a name can come next, keywords that can also be names are not listed.
fn expected(state: usize) -> String {
    let takes = |token: Token| ACTIONS[state][token as usize].is_some();
    let mut listed: Vec<String> = Token::iter()
        .filter(|&token| takes(token) && !(takes(Token::Word) && NAME_KEYWORDS.contains(&token)))
        .map(|token| match token {
            Token::DecimalLiteral
            | Token::FloatLiteral
            | Token::BinaryLiteral
            | Token::OctalLiteral
            | Token::HexLiteral
            | Token::DurationLiteral => "a number".to_string(),
            Token::StringLiteral => "a string".to_string(),
            Token::Word => "a name".to_string(),
            Token::Whitespace => "a space".to_string(),
            Token::Comment => "a comment".to_string(),
            Token::Eof => "the end of the text".to_string(),
            _ => {
                let (pattern, _) = TOKEN_RULES
                    .iter()
                    .find(|(_, rule)| *rule == token)
                    .expect("every other token has a rule");
                match pattern.strip_prefix("(?i-u)") {
                    Some(keyword) => keyword.trim_end_matches(r"\b").to_string(),
                    None => format!("'{}'", pattern.replace('\\', "")),
                }
            }
        })
        .collect();
    // Once for all kinds of number: their tokens are next to each other.
    listed.dedup();
    listed.dedup();
    match listed.as_slice() {
        [] => "nothing".to_string(),
        [one] => one.clone(),
        [rest @ .., last] => format!("{} or {last}", rest.join(", ")),
    }
}

/// The number of a state of the parser's automaton.
type StateId = u16;

/// The number of a production of the grammar, in `PRODUCTIONS`.
type ProductionId = u16;

/// What the parser does next, given the state it's in and the next token.
#[derive(Debug, Clone, Copy)]
enum Action {
    /// Takes the token, and goes to the state.
    Shift(StateId),
    /// Pops the production's right-hand side and pushes its left-hand side.
    Reduce(ProductionId),
    /// The statement is complete.
    Accept,
}

/// Generated by `build/` (see `build/table.rs`).
mod table {
    #[allow(clippy::wildcard_imports, clippy::enum_glob_use)]
    use super::{Action::*, NonTerminal::*, *};
    include!(concat!(env!("OUT_DIR"), "/parse_table.rs"));
}

use table::{ACTIONS, GOTOS, PRODUCTIONS};
