//! What each part of the grammar can start with.

use crate::grammar::{Production, Symbol, Terminal};
use crate::symbols::NonTerminal;
use std::collections::{BTreeMap, BTreeSet};

/// The tokens a sequence of symbols can start with.
#[derive(Default)]
pub(super) struct First {
    pub tokens: BTreeSet<Terminal>,
    /// Whether it can have no tokens at all, as `WhereClause` can.
    pub can_be_empty: bool,
}

/// The `First` of each nonterminal.
pub(super) struct FirstSets(BTreeMap<NonTerminal, First>);

impl FirstSets {
    /// What a nonterminal can start with depends on the nonterminals in its productions. So every
    /// set starts empty, and we go over the productions, adding what we find, until a whole pass
    /// adds nothing.
    pub fn new(productions: &[Production]) -> Self {
        let mut sets = FirstSets(BTreeMap::new());
        for production in productions {
            sets.0.entry(production.lhs).or_default();
        }

        let mut changed = true;
        while changed {
            changed = false;
            for production in productions {
                let found = sets.of(&production.rhs);
                let known = sets.0.get_mut(&production.lhs).expect("seeded above");
                for token in found.tokens {
                    changed |= known.tokens.insert(token);
                }
                if found.can_be_empty && !known.can_be_empty {
                    known.can_be_empty = true;
                    changed = true;
                }
            }
        }
        sets
    }

    /// What `symbols` can start with, skipping past any that can be empty: `WhereClause
    /// LimitClause ;` can start with `WHERE`, `LIMIT` or `;`.
    pub fn of(&self, symbols: &[Symbol]) -> First {
        let mut tokens = BTreeSet::new();
        for symbol in symbols {
            match symbol {
                Symbol::Terminal(token) => {
                    tokens.insert(*token);
                    return First { tokens, can_be_empty: false };
                }
                Symbol::NonTerminal(nonterminal) => {
                    let first = &self.0[nonterminal];
                    tokens.extend(&first.tokens);
                    if !first.can_be_empty {
                        return First { tokens, can_be_empty: false };
                    }
                }
            }
        }
        First { tokens, can_be_empty: true }
    }
}
