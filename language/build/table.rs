//! The parse table: what the parser does in each state, for each token that may come next.
//!
//! The parser reads a statement's tokens from left to right, keeping a stack of states (see
//! `states.rs`). For each state and next token, the table says what it does:
//! - shift: take the token, and go to another state;
//! - reduce: the tokens on top of the stack complete a rule, so replace them with its left-hand
//!   side (e.g. `a`, `+` and `b` make `Sum`), then go to the state given by the gotos;
//! - accept: the whole statement is read.
//!
//! If some state and token would need two actions, the grammar isn't LR(1): the build fails, and
//! lists each such conflict.

mod first;
mod states;

use crate::grammar::{Production, Symbol, Terminal};
use crate::symbols::NonTerminal;
use states::State;
use std::collections::BTreeSet;
use strum::IntoEnumIterator;

/// The number of a state: its row in the table.
type StateId = usize;

/// The number of a production: its position in the grammar.
type ProductionId = usize;

pub(super) struct ParseTable {
    /// The action of each state on each token: `actions[state][token as usize]`.
    pub actions: Vec<Vec<Option<Action>>>,
    /// The state each state goes to after each nonterminal: `gotos[state][nonterminal as usize]`.
    pub gotos: Vec<Vec<Option<StateId>>>,
}

#[derive(Debug, Clone, Copy)]
#[expect(dead_code, reason = "its numbers are only written, with `{:?}`, into the generated code")]
pub(super) enum Action {
    Shift(StateId),
    Reduce(ProductionId),
    Accept,
}

impl ParseTable {
    /// Builds the table of a grammar, whose statements start with `Start`.
    ///
    /// # Errors
    /// A line for each conflict, if the grammar isn't LR(1). The same one can turn up in many
    /// states, and is listed once.
    pub fn build(productions: &[Production]) -> Result<ParseTable, BTreeSet<String>> {
        let mut table = ParseTable { actions: Vec::new(), gotos: Vec::new() };
        let mut conflicts = BTreeSet::new();
        for state in states::states(productions) {
            table.add_row(&state, productions, &mut conflicts);
        }

        if conflicts.is_empty() { Ok(table) } else { Err(conflicts) }
    }

    fn add_row(
        &mut self,
        state: &State,
        productions: &[Production],
        conflicts: &mut BTreeSet<String>,
    ) {
        let mut actions = vec![None; Terminal::iter().count()];
        let mut gotos = vec![None; NonTerminal::iter().count()];

        // A state has a single move on each symbol, so these never conflict.
        for (&symbol, &next) in &state.moves {
            match symbol {
                Symbol::Terminal(token) => actions[token as usize] = Some(Action::Shift(next)),
                Symbol::NonTerminal(nonterminal) => gotos[nonterminal as usize] = Some(next),
            }
        }

        for &(token, production) in &state.complete {
            let action = match productions[production].lhs {
                NonTerminal::Start => Action::Accept,
                _ => Action::Reduce(production),
            };
            let cell = &mut actions[token as usize];
            match *cell {
                None => *cell = Some(action),
                Some(existing) => {
                    let existing = describe(existing, productions);
                    let action = describe(action, productions);
                    conflicts.insert(format!("before {token:?}: {existing}, or {action}"));
                }
            }
        }

        self.actions.push(actions);
        self.gotos.push(gotos);
    }
}

/// `action` in a conflict's line, as `reduce Sum ::= [NonTerminal(Product)]`.
fn describe(action: Action, productions: &[Production]) -> String {
    match action {
        Action::Shift(_) => "shift".to_string(),
        Action::Reduce(id) => {
            let Production { lhs, rhs } = &productions[id];
            format!("reduce {lhs:?} ::= {rhs:?}")
        }
        Action::Accept => "accept".to_string(),
    }
}
