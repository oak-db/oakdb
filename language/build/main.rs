//! Builds the parser's table and the tokenizer's DFA at compile time, into `OUT_DIR`, where
//! `src/parser.rs` and `src/tokenizer.rs` include them from.
//!
//! To see what it built, look in `target/debug/build/language-*/out/` (or `release`):
//! `parse_table.rs` is plain Rust, and `tokens.dfa` is the DFA's bytes.

mod grammar;
#[path = "../src/symbols.rs"]
mod symbols;
mod table;

use regex_automata::dfa::{StartKind, dense};
use std::error::Error;
use std::path::PathBuf;
use std::{env, fs};

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo:rerun-if-changed=build");
    println!("cargo:rerun-if-changed=src/symbols.rs");
    let out = PathBuf::from(env::var("OUT_DIR")?);

    // The parse table, each value written with `{:?}`, as Rust writes it.
    let grammar = grammar::productions();
    let table = table::ParseTable::build(&grammar)
        .map_err(|conflicts| format!("the grammar isn't LR(1); conflicts: {conflicts:#?}"))?;
    let productions: Vec<_> = grammar.iter().map(|p| (p.lhs, p.rhs.len())).collect();
    let (actions, gotos) = (&table.actions, &table.gotos);
    let (states, terminals, nonterminals) = (actions.len(), actions[0].len(), gotos[0].len());
    let parse_table = format!(
        "pub(super) static PRODUCTIONS: [(NonTerminal, usize); {}] = {productions:?};\n\
         pub(super) static ACTIONS: [[Option<Action>; {terminals}]; {states}] = {actions:?};\n\
         pub(super) static GOTOS: [[Option<StateId>; {nonterminals}]; {states}] = {gotos:?};\n",
        productions.len()
    );
    fs::write(out.join("parse_table.rs"), parse_table)?;

    // The tokenizer's DFA, as bytes it reads in place.
    let patterns: Vec<&str> = symbols::TOKEN_RULES.iter().map(|(pattern, _)| *pattern).collect();
    let config = dense::Config::new().start_kind(StartKind::Anchored).minimize(true);
    let dfa = dense::Builder::new().configure(config).build_many(&patterns)?;
    let (bytes, padding) = dfa.to_bytes_native_endian();
    fs::write(out.join("tokens.dfa"), &bytes[padding..])?;
    Ok(())
}
