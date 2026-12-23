//! The query language. It parses text into statements ([`syntax::Statement`]) and function
//! declarations ([`syntax::Declaration`]). It analyses a statement into a [`typed::Statement`],
//! which the engine runs.
//!
//! Text is parsed by where it comes from:
//! - [`parse_statements`]: what a client sends, into its statements;
//! - [`parse_declarations`]: a file the engine loads as it starts, into its declarations of
//!   functions.
//!
//! Client inputs can't declare functions, and a file can't have statements.
//!
//! Parsing runs in three steps:
//! - `tokenizer` splits the text into tokens;
//! - `parser` parses them into syntax trees, by the grammar in `build/grammar.rs`;
//! - `ast` builds the statements and declarations from the trees.
//!
//! [`analyze`] then turns a statement into a `typed::Statement`, in two steps:
//! - `check` checks it follows the language's rules;
//! - `typing` finds the type of each value, and checks every operation takes the types it's given.
//!
//! A declaration is analysed by [`functions::Functions`] as it's added: it checks the declaration,
//! then types the body once for each signature.
//!
//! Both build on types the engine shares:
//! - [`syntax`]: a statement, a function's declaration, and their values, as written;
//! - [`typed`]: the analysed statement and its typed values, which the engine computes or compiles;
//! - [`types`]: the types a value or a column can have;
//! - [`value`]: values, used both in stored rows and in results;
//! - [`schema`]: a table's schema;
//! - [`functions`]: every function a statement can call;
//! - [`time`]: reading and writing TIME values as dates;
//! - [`duration`]: writing DURATION values with their units.
//!
//! [`highlight`] says what each stretch of a text is, for tools such as editors.

mod analyze;
mod ast;
mod check;
pub mod duration;
pub mod error;
pub mod functions;
pub mod highlight;
mod parser;
pub mod schema;
mod symbols;
pub mod syntax;
pub mod time;
mod tokenizer;
pub mod typed;
pub mod types;
mod typing;
pub mod uuid;
pub mod value;

pub use analyze::Context;
pub use error::{Error, ErrorKind, Label};

use syntax::{Declaration, Source};

/// Parses `source`, what a client sends, into its statements.
///
/// # Errors
/// At the first syntax error, or at a declaration: only library files declare.
pub fn parse_statements(source: Source<'_>) -> Result<Vec<syntax::Statement<'_>>, Error<'_>> {
    parse_all(source)?
        .into_iter()
        .map(|parsed| match parsed {
            ast::Parsed::Statement(statement) => Ok(statement),
            ast::Parsed::Declaration(declaration) => Err(Error::new(
                ErrorKind::Invalid,
                declaration.text,
                "only library files can make declarations".to_string(),
            )),
        })
        .collect()
}

/// Parses `source`, a file the engine loads as it starts, into its declarations.
///
/// # Errors
/// At the first syntax error, or at a statement: library files only declare.
pub fn parse_declarations(source: Source<'_>) -> Result<Vec<Declaration<'_>>, Error<'_>> {
    parse_all(source)?
        .into_iter()
        .map(|parsed| match parsed {
            ast::Parsed::Declaration(declaration) => Ok(declaration),
            ast::Parsed::Statement(statement) => Err(Error::new(
                ErrorKind::Invalid,
                statement.text,
                "library files can only make declarations".to_string(),
            )),
        })
        .collect()
}

/// Parses `source` into its statements and declarations.
///
/// # Errors
/// At the first token out of place, or at the end if it ends abruptly.
fn parse_all(source: Source<'_>) -> Result<Vec<ast::Parsed<'_>>, Error<'_>> {
    let tokens = tokenizer::tokenize(source)?;
    let mut parsed = Vec::new();
    let mut at = 0;
    while let Some(tree) = parser::parse_next(source, &tokens, &mut at) {
        parsed.push(ast::build(&tree?)?);
    }
    Ok(parsed)
}

/// Checks and types `statement` with the context the engine gives it.
///
/// # Errors
/// At the first rule it breaks, or the first value of a type its use doesn't take.
pub fn analyze<'t, C: Context>(
    statement: &syntax::Statement<'t>,
    context: &C,
) -> Result<typed::Statement, Error<'t>> {
    analyze::statement(statement, context)
}
