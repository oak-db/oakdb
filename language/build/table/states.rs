//! The states of the parser, by the canonical LR(1) construction.
//!
//! A state is every place in the grammar's rules the tokens read so far might have taken the
//! parser to. Each such place is an item: a rule with a dot where the parser is in it, and the
//! token that must come after the rule. In `Sum ::= Sum + • Product`, the parser has read a sum
//! and a `+`, and expects a product.

use super::first::FirstSets;
use super::{ProductionId, StateId};
use crate::grammar::{Production, Symbol, Terminal};
use crate::symbols::NonTerminal;
use std::collections::{BTreeMap, BTreeSet};

pub(super) struct State {
    /// The state the parser goes to after each symbol it may read here.
    pub moves: BTreeMap<Symbol, StateId>,
    /// The productions that may be complete here, each with the token that must come next.
    pub complete: Vec<(Terminal, ProductionId)>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Item {
    production: ProductionId,
    /// The dot is before `rhs[dot]`, or at the end when the production is complete.
    dot: usize,
    /// The token that must come after the production.
    lookahead: Terminal,
}

/// Every state of the parser. The first is the start of a statement.
pub(super) fn states(productions: &[Production]) -> Vec<State> {
    let first = FirstSets::new(productions);

    // Each state is known by its kernel: the items that a move leads to, before their closure.
    let start = starts_of(NonTerminal::Start, Terminal::Eof, productions);
    let mut ids = BTreeMap::from([(start.clone(), 0)]);
    let mut kernels = vec![start];

    let mut states = Vec::new();
    // Building a state may find new ones, which go to the end of the list.
    while let Some(kernel) = kernels.get(states.len()) {
        let mut complete = Vec::new();
        let mut next_kernels: BTreeMap<Symbol, BTreeSet<Item>> = BTreeMap::new();
        for item in closure(kernel, productions, &first) {
            match productions[item.production].rhs.get(item.dot) {
                Some(&symbol) => {
                    next_kernels
                        .entry(symbol)
                        .or_default()
                        .insert(Item { dot: item.dot + 1, ..item });
                }
                None => complete.push((item.lookahead, item.production)),
            }
        }

        let mut moves = BTreeMap::new();
        for (symbol, kernel) in next_kernels {
            let id = *ids.entry(kernel).or_insert_with_key(|kernel| {
                kernels.push(kernel.clone());
                kernels.len() - 1
            });
            moves.insert(symbol, id);
        }
        states.push(State { moves, complete });
    }
    states
}

/// The closure of `kernel`: its items, and every item they imply. When the dot is before a
/// nonterminal, as in `Sum ::= Sum + • Product`, the parser may be at the start of any of that
/// nonterminal's productions too (e.g. `Product ::= • Unary`).
///
/// A new item's lookahead is whatever can follow the nonterminal in the item that added it. In
/// `Factor ::= ( • Expr )` that's `)`. In `SelectItem ::= • Expr` nothing follows `Expr`, so it's
/// whatever follows the `SelectItem`, its own lookahead.
fn closure(
    kernel: &BTreeSet<Item>,
    productions: &[Production],
    first: &FirstSets,
) -> BTreeSet<Item> {
    let mut closure = kernel.clone();
    // The items still to expand: new ones can add more.
    let mut pending: Vec<Item> = kernel.iter().copied().collect();

    while let Some(item) = pending.pop() {
        let rest = &productions[item.production].rhs[item.dot..];
        let [Symbol::NonTerminal(nonterminal), after @ ..] = rest else { continue };

        let mut following = first.of(after);
        if following.can_be_empty {
            following.tokens.insert(item.lookahead);
        }
        for lookahead in following.tokens {
            for new_item in starts_of(*nonterminal, lookahead, productions) {
                if closure.insert(new_item) {
                    pending.push(new_item);
                }
            }
        }
    }
    closure
}

/// An item at the start of each production of `nonterminal`.
fn starts_of(
    nonterminal: NonTerminal,
    lookahead: Terminal,
    productions: &[Production],
) -> BTreeSet<Item> {
    let mut items = BTreeSet::new();
    for (id, production) in productions.iter().enumerate() {
        if production.lhs == nonterminal {
            items.insert(Item { production: id, dot: 0, lookahead });
        }
    }
    items
}
