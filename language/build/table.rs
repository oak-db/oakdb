//! The parse table, built from the grammar by the canonical LR(1) construction.
//!
//! The parser reads a statement's tokens from left to right, keeping a stack of states. A state is
//! every place in the grammar's rules the tokens read so far might have taken it to. Each such
//! place is an item: a rule with a dot where the parser is in it, and the token that must come
//! after it once it's complete. In `Sum ::= Sum + • Product`, the parser has read a sum and a `+`,
//! and expects a product.
//!
//! For each state and next token, the table says what the parser does:
//! - shift: take the token, and go to another state;
//! - reduce: the tokens on top of the stack complete a rule, so replace them with its left-hand
//!   side (e.g. `a`, `+` and `b` make `Sum`), then go to the state given by `GOTO`;
//! - accept: the whole statement is read.
//!
//! If some state and token would need two actions, the grammar is ambiguous (it isn't LR(1)),
//! and the build fails, listing each such conflict.

use crate::grammar::{Production, Symbol, Terminal};
use crate::symbols::NonTerminal;
use std::collections::{BTreeMap, BTreeSet};
use strum::IntoEnumIterator;

/// A place the parser may be in a production: the dot sits before `rhs[dot_index]`, or at the end
/// when the production is complete and can be reduced. `lookahead` is the token that must come
/// next for that reduction to be right.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct LR1Item {
    production_index: ProductionId,
    dot_index: usize,
    lookahead: Terminal,
}

pub(super) type StateId = usize;
type ProductionId = usize;

/// The FIRST set of each symbol: every token it can begin with, plus `None` if it can be empty.
type FirstSets = BTreeMap<Symbol, BTreeSet<Option<Terminal>>>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Action {
    Shift(StateId),
    Reduce(ProductionId),
    Accept,
}

/// A state and next token that need two actions: a shift and a reduce, or two reduces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Conflict {
    state: StateId,
    terminal: Terminal,
    existing: Action,
    incoming: Action,
}

pub(super) struct LR1Table {
    pub productions: Vec<Production>,
    /// The action of each state on each token: `actions[state][token as usize]`.
    pub actions: Vec<Vec<Option<Action>>>,
    /// The state each state goes to after each nonterminal: `gotos[state][nonterminal as usize]`.
    pub gotos: Vec<Vec<Option<StateId>>>,
}

/// The grammar with lookups the construction needs often, computed once.
struct Grammar {
    productions: Vec<Production>,
    /// The productions of each nonterminal.
    by_lhs: BTreeMap<NonTerminal, Vec<ProductionId>>,
    first: FirstSets,
}

impl Grammar {
    fn new(productions: Vec<Production>) -> Self {
        let mut by_lhs: BTreeMap<NonTerminal, Vec<ProductionId>> = BTreeMap::new();
        for (production_index, production) in productions.iter().enumerate() {
            by_lhs.entry(production.lhs).or_default().push(production_index);
        }
        let first = first_sets(&productions);
        Grammar { productions, by_lhs, first }
    }

    /// The symbol right after `item`'s dot; `None` if the item is complete.
    fn next_symbol(&self, item: LR1Item) -> Option<&Symbol> {
        self.productions[item.production_index].rhs.get(item.dot_index)
    }

    /// The closure of `items`: them, and every item they imply. When an item's dot is before a
    /// nonterminal, as in `Sum ::= Sum + • Product`, the parser may be at the start of any of that
    /// nonterminal's productions too (e.g. `Product ::= • Power`).
    ///
    /// A new item's lookahead is whatever can follow the nonterminal in the item that added it. In
    /// `Factor ::= ( • Expr )` that's `)`. In `SelectItem ::= • Expr` nothing follows `Expr`, so
    /// it's whatever follows the `SelectItem`, its own lookahead.
    ///
    /// New items can add more items, so this repeats until nothing new turns up.
    fn closure(&self, items: BTreeSet<LR1Item>) -> BTreeSet<LR1Item> {
        // The items still to expand.
        let mut pending: Vec<LR1Item> = items.iter().copied().collect();
        let mut closure = items;

        while let Some(item) = pending.pop() {
            // Only an item whose dot is before a nonterminal adds items.
            let Some(Symbol::NonTerminal(nonterminal)) = self.next_symbol(item) else {
                continue;
            };

            // The tokens that can come after the nonterminal.
            let after = &self.productions[item.production_index].rhs[item.dot_index + 1..];
            let mut lookaheads = Vec::new();
            for token in first_of_sequence(after, &self.first) {
                match token {
                    Some(token) => lookaheads.push(token),
                    None => lookaheads.push(item.lookahead),
                }
            }

            // Every production of the nonterminal, from its start, with each of those lookaheads.
            for lookahead in lookaheads {
                for &production_index in &self.by_lhs[nonterminal] {
                    let new_item = LR1Item { production_index, dot_index: 0, lookahead };
                    if closure.insert(new_item) {
                        pending.push(new_item);
                    }
                }
            }
        }

        closure
    }

    /// The state the parser goes to from `items` on `symbol`: each item whose dot is before
    /// `symbol`, with the dot moved past it, and the closure of those.
    fn goto(&self, items: &BTreeSet<LR1Item>, symbol: &Symbol) -> BTreeSet<LR1Item> {
        let moved = items
            .iter()
            .filter(|&&item| self.next_symbol(item) == Some(symbol))
            .map(|&item| LR1Item { dot_index: item.dot_index + 1, ..item })
            .collect();
        self.closure(moved)
    }
}

/// The FIRST set of every symbol. A token's is just itself. A nonterminal's is everything its
/// productions can start with, but those depend on other nonterminals' first sets.
/// So every set starts empty, and we keep going over the productions, adding what
/// we find, until a whole pass adds nothing.
fn first_sets(productions: &[Production]) -> FirstSets {
    let mut first = FirstSets::new();

    // A token starts with itself.
    for terminal in Terminal::iter() {
        first.entry(Symbol::Terminal(terminal)).or_default().insert(Some(terminal));
    }

    // A nonterminal starts with nothing known yet.
    for production in productions {
        first.entry(Symbol::NonTerminal(production.lhs)).or_default();
    }

    let mut changed = true;
    while changed {
        changed = false;
        for production in productions {
            // What this production can start with, from the sets as they are so far.
            let rhs_first = first_of_sequence(&production.rhs, &first);

            // Add it to its nonterminal's set.
            let entry = first.get_mut(&Symbol::NonTerminal(production.lhs)).expect("seeded above");
            let before = entry.len();
            entry.extend(rhs_first);

            if entry.len() != before {
                // It grew, so others may grow too: go over the productions again.
                changed = true;
            }
        }
    }

    first
}

/// What `symbols` can start with, skipping past any that can be empty: `WhereClause GroupByClause
/// ;` can start with `WHERE`, `GROUP` or `;`. `None` if they can all be empty.
fn first_of_sequence(symbols: &[Symbol], first: &FirstSets) -> BTreeSet<Option<Terminal>> {
    let mut result = BTreeSet::new();
    for symbol in symbols {
        let symbol_first = &first[symbol];
        result.extend(symbol_first.iter().copied().flatten().map(Some));
        if !symbol_first.contains(&None) {
            return result;
        }
    }
    result.insert(None);
    result
}

/// Records `action` for `state` on `terminal`, unless the cell already holds another: then it
/// keeps that one, and returns the conflict.
fn set_action(
    actions: &mut [Vec<Option<Action>>],
    state: StateId,
    terminal: Terminal,
    action: Action,
) -> Result<(), Conflict> {
    match &actions[state][terminal as usize] {
        Some(existing) if *existing != action => {
            Err(Conflict { state, terminal, existing: existing.clone(), incoming: action })
        }
        _ => {
            actions[state][terminal as usize] = Some(action);
            Ok(())
        }
    }
}

impl LR1Table {
    /// Builds the table of `productions`, which must start statements with `Start`.
    ///
    /// # Errors
    /// Every conflict, if the grammar isn't LR(1).
    pub fn generate(productions: Vec<Production>) -> Result<Self, Vec<Conflict>> {
        let grammar = Grammar::new(productions);
        let (terminals, nonterminals) = (Terminal::iter().count(), NonTerminal::iter().count());
        let mut actions = vec![vec![None; terminals]];
        let mut gotos = vec![vec![None; nonterminals]];
        let mut conflicts = Vec::new();

        // First, the states and the moves between them. State 0 is the start of a statement.
        // From each state, the parser moves on each symbol right after a dot: a shift for a
        // token, a GOTO for a nonterminal. A move to a new state adds it to the list.
        let start = grammar.by_lhs[&NonTerminal::Start]
            .iter()
            .map(|&production_index| LR1Item {
                production_index,
                dot_index: 0,
                lookahead: Terminal::Eof,
            })
            .collect();
        let mut states: Vec<BTreeSet<LR1Item>> = vec![grammar.closure(start)];
        let mut ids: BTreeMap<BTreeSet<LR1Item>, StateId> =
            BTreeMap::from([(states[0].clone(), 0)]);
        let mut state_id = 0;
        while state_id < states.len() {
            let symbols: BTreeSet<Symbol> = states[state_id]
                .iter()
                .filter_map(|&item| grammar.next_symbol(item))
                .cloned()
                .collect();
            for symbol in symbols {
                let next = grammar.goto(&states[state_id], &symbol);
                let next_id = *ids.entry(next).or_insert_with_key(|next| {
                    states.push(next.clone());
                    actions.push(vec![None; terminals]);
                    gotos.push(vec![None; nonterminals]);
                    states.len() - 1
                });
                match symbol {
                    Symbol::Terminal(terminal) => {
                        let shift = Action::Shift(next_id);
                        conflicts.extend(set_action(&mut actions, state_id, terminal, shift).err());
                    }
                    // A state has one move on each symbol, so a GOTO never conflicts.
                    Symbol::NonTerminal(nonterminal) => {
                        gotos[state_id][nonterminal as usize] = Some(next_id);
                    }
                }
            }
            state_id += 1;
        }

        // Then the reductions: in each state, a complete item reduces its production when its
        // lookahead comes next, and a complete `Start` accepts the statement. A cell that a shift
        // or another reduction already holds is a conflict.
        for (state_id, items) in states.iter().enumerate() {
            for &item in items {
                let production = &grammar.productions[item.production_index];
                if item.dot_index < production.rhs.len() {
                    continue;
                }
                let (terminal, action) = if production.lhs == NonTerminal::Start {
                    (Terminal::Eof, Action::Accept)
                } else {
                    (item.lookahead, Action::Reduce(item.production_index))
                };
                conflicts.extend(set_action(&mut actions, state_id, terminal, action).err());
            }
        }

        if !conflicts.is_empty() {
            return Err(conflicts);
        }
        Ok(LR1Table { productions: grammar.productions, actions, gotos })
    }
}
