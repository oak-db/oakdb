//! What each stretch of a text is, for an editor to color it: a keyword, a type, a function's name,
//! a column's, and so on.
//!
//! Tokens give most classes. Names get theirs from the syntax tree, one statement at a time, so a
//! statement that doesn't parse yet only loses its own names' classes.

use crate::parser::{self, SyntaxTree};
use crate::symbols::{NonTerminal, Token};
use crate::syntax::{Source, Text};
use crate::tokenizer;
use std::collections::BTreeMap;

/// What a stretch of text is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    Keyword,
    /// A type, as `f64`, or a set of them, as `number`.
    Type,
    /// A `TIME`'s unit, as the `s` of `TIME(s)`.
    Unit,
    Number,
    String,
    Comment,
    Operator,
    Function,
    /// A function's parameter, where it's declared and where its body reads it.
    Parameter,
    /// A function's type variable, as the `N` of `<N: number>`.
    TypeVariable,
    Table,
    Column,
}

/// A stretch of text, and what it is.
#[derive(Debug, Clone, Copy)]
pub struct Highlight<'t> {
    pub text: Text<'t>,
    pub class: Class,
    /// Whether it's a name where it's declared, not used: a function's in its signature, a column's
    /// in its `CREATE TABLE`.
    pub declaration: bool,
    /// Whether it's a doc comment, a `///` line.
    pub documentation: bool,
}

/// Each highlighted stretch of `text`, in order. Spaces and punctuation are skipped, and an
/// unclosed string or `/*` comment runs to the end.
#[must_use]
pub fn highlight(text: &str) -> Vec<Highlight<'_>> {
    let source = Source::Input(text);
    // Keyed by where each starts, so a class from the tree replaces the token's.
    let mut highlights = BTreeMap::new();
    let mut tokens = Vec::new();
    let mut cursor = 0;
    while let Some(c) = text[cursor..].chars().next() {
        let Ok(token) = tokenizer::next(source, cursor) else {
            let class = match c {
                '\'' => Class::String,
                '/' => Class::Comment,
                _ => {
                    cursor += c.len_utf8();
                    continue;
                }
            };
            highlights.insert(cursor, plain(Text::of(source, cursor..text.len()), class));
            break;
        };
        cursor = token.text.end();
        if let Some(class) = of_token(token.token) {
            // `///`, but not a line of slashes.
            let comment = token.text.as_str();
            let documentation = token.token == Token::Comment
                && comment.starts_with("///")
                && !comment.starts_with("////");
            highlights.insert(
                token.text.start(),
                Highlight { documentation, ..plain(token.text, class) },
            );
        }
        if token.token != Token::Whitespace && token.token != Token::Comment {
            tokens.push(token);
        }
    }

    // After a statement that doesn't parse, carry on after the next `;`. That's a guess, and a
    // wrong one miscolors a few names.
    let mut at = 0;
    while let Some(tree) = parser::parse_next(source, &tokens, &mut at) {
        if let Ok(tree) = tree {
            names(&tree, false, &mut highlights);
        } else {
            let semicolon = tokens[at..].iter().position(|token| token.token == Token::Semicolon);
            at = semicolon.map_or(tokens.len(), |i| at + i + 1);
        }
    }
    highlights.into_values().collect()
}

/// A highlight of `text` as `class`, neither a declaration nor a doc.
fn plain(text: Text, class: Class) -> Highlight {
    Highlight { text, class, declaration: false, documentation: false }
}

/// A token's class on its own: `None` for spaces, punctuation and names, which get theirs from
/// the tree.
#[allow(clippy::too_many_lines)] // One arm per token.
fn of_token(token: Token) -> Option<Class> {
    match token {
        Token::Select
        | Token::Insert
        | Token::Delete
        | Token::Flush
        | Token::Create
        | Token::Drop
        | Token::Show
        | Token::Describe
        | Token::Explain
        | Token::Analyze
        | Token::Into
        | Token::Values
        | Token::From
        | Token::Asof
        | Token::Join
        | Token::On
        | Token::Where
        | Token::Group
        | Token::Window
        | Token::Partition
        | Token::Over
        | Token::Rows
        | Token::Range
        | Token::Between
        | Token::Unbounded
        | Token::Preceding
        | Token::Current
        | Token::Row
        | Token::Order
        | Token::By
        | Token::Asc
        | Token::Desc
        | Token::Limit
        | Token::As
        | Token::Table
        | Token::Tables
        | Token::Key
        | Token::Inline
        | Token::Nullable
        | Token::Codec
        | Token::Delta
        | Token::Zigzag
        | Token::Xor
        | Token::ByteSplit
        | Token::Rle
        | Token::Bitpack
        | Token::Dictionary
        | Token::Compress
        | Token::Uncompressed
        | Token::Lz4
        | Token::Zstd
        | Token::TableDefault
        | Token::Tabular
        | Token::Columnar
        | Token::Function
        | Token::Aggregate
        | Token::Functions
        | Token::Const
        | Token::Start
        | Token::Step
        | Token::Merge
        | Token::Empty
        | Token::When
        | Token::Left
        | Token::Right
        | Token::True
        | Token::False
        | Token::Null
        | Token::Is
        | Token::And
        | Token::Or
        | Token::Not => Some(Class::Keyword),
        Token::TypeI8
        | Token::TypeI16
        | Token::TypeI32
        | Token::TypeI64
        | Token::TypeU8
        | Token::TypeU16
        | Token::TypeU32
        | Token::TypeU64
        | Token::TypeF32
        | Token::TypeF64
        | Token::TypeBool
        | Token::TypeTime
        | Token::TypeText
        | Token::TypeBlob
        | Token::TypeUuid
        | Token::TypeDuration
        | Token::SetSigned
        | Token::SetUnsigned
        | Token::SetInteger
        | Token::SetFloat
        | Token::SetNumber
        | Token::SetString
        | Token::SetOrdered
        | Token::SetAny => Some(Class::Type),
        Token::DecimalLiteral
        | Token::FloatLiteral
        | Token::BinaryLiteral
        | Token::OctalLiteral
        | Token::HexLiteral
        | Token::DurationLiteral => Some(Class::Number),
        Token::StringLiteral => Some(Class::String),
        Token::Comment => Some(Class::Comment),
        Token::Plus
        | Token::Minus
        | Token::Star
        | Token::Slash
        | Token::Percent
        | Token::Caret
        | Token::Ampersand
        | Token::Pipe
        | Token::Hash
        | Token::LessLess
        | Token::GreaterGreater
        | Token::LessEqual
        | Token::GreaterEqual
        | Token::NotEqual
        | Token::Less
        | Token::Greater
        | Token::Equal
        | Token::Arrow
        | Token::Ellipsis
        | Token::Dot => Some(Class::Operator),
        // A unit can be a name too, as the column `m`: the tree says which.
        Token::UnitDays
        | Token::UnitHours
        | Token::UnitMinutes
        | Token::UnitSeconds
        | Token::UnitMilliseconds
        | Token::UnitMicroseconds
        | Token::UnitNanoseconds
        | Token::Word
        | Token::Whitespace
        | Token::LParen
        | Token::RParen
        | Token::LBrace
        | Token::RBrace
        | Token::Comma
        | Token::Semicolon
        | Token::Colon
        | Token::ColonColon
        | Token::Eof => None,
    }
}

/// Marks the names and units in `tree`. In a function's body (`in_body`), a bare name is a
/// parameter, not a column.
fn names<'t>(
    tree: &SyntaxTree<'t>,
    in_body: bool,
    highlights: &mut BTreeMap<usize, Highlight<'t>>,
) {
    let SyntaxTree::Node(node, children) = tree else {
        return;
    };
    let mut mark = |child: &SyntaxTree<'t>, class: Class, declaration: bool| {
        if let Some(token) = child.first_token() {
            let highlight = Highlight { declaration, ..plain(token.text, class) };
            highlights.insert(token.text.start(), highlight);
        }
    };
    // The nodes whose names, of one nonterminal, are all of one class.
    let same_class = match node {
        NonTerminal::InsertStatement
        | NonTerminal::DeleteStatement
        | NonTerminal::FlushStatement
        | NonTerminal::DropTableStatement
        | NonTerminal::DescribeTableStatement => {
            Some((NonTerminal::Identifier, Class::Table, false))
        }
        NonTerminal::DescribeFunctionStatement => {
            Some((NonTerminal::FunctionName, Class::Function, false))
        }
        NonTerminal::ColumnDef | NonTerminal::SelectItem => {
            Some((NonTerminal::Identifier, Class::Column, true))
        }
        NonTerminal::ColumnList => Some((NonTerminal::Identifier, Class::Column, false)),
        NonTerminal::Parameter => Some((NonTerminal::Identifier, Class::Parameter, true)),
        NonTerminal::Generic => Some((NonTerminal::Identifier, Class::TypeVariable, true)),
        NonTerminal::TypeExpr => Some((NonTerminal::Identifier, Class::TypeVariable, false)),
        _ => None,
    };
    if let Some((name, class, declaration)) = same_class {
        for child in children.iter().filter(|child| is(child, name)) {
            mark(child, class, declaration);
        }
    }
    match node {
        // `CREATE TABLE t (...) KEY ts`: the table's, then its key column's. A `KEY (symbol, ts)`'s
        // are a `ColumnList`'s.
        NonTerminal::CreateTableStatement => {
            let mut names = children.iter().filter(|child| is(child, NonTerminal::Identifier));
            if let Some(table) = names.next() {
                mark(table, Class::Table, true);
            }
            if let Some(key) = names.next() {
                mark(key, Class::Column, false);
            }
        }
        // `trades AS t`
        NonTerminal::TableReference => {
            for (i, name) in children.iter().step_by(2).enumerate() {
                mark(name, Class::Table, i == 1);
            }
        }
        NonTerminal::FunctionSignature => {
            if let Some(name) = children.first() {
                mark(name, Class::Function, true);
            }
        }
        // Their `<`, `>` and `|` are punctuation, not the operators they'd be in a value.
        NonTerminal::Generics | NonTerminal::TypeSet => {
            unmark_leaves(children, highlights);
        }
        // A set of types by its name, as `number`.
        NonTerminal::TypeSetItem => {
            if let [word @ SyntaxTree::Leaf(_)] = children.as_slice() {
                mark(word, Class::Type, false);
            }
        }
        NonTerminal::TimeUnitName => {
            for child in children {
                mark(child, Class::Unit, false);
            }
        }
        NonTerminal::Factor => match children.as_slice() {
            [name] if is(name, NonTerminal::Identifier) => {
                mark(name, if in_body { Class::Parameter } else { Class::Column }, false);
            }
            // `t.price`; in a body, it's an aggregate of `LEFT` or `RIGHT`.
            [table, _dot, column, ..] if is(table, NonTerminal::Identifier) && !in_body => {
                mark(table, Class::Table, false);
                mark(column, Class::Column, false);
            }
            // A call: the `<` and `>` of `now::<time(s)>()` are punctuation too.
            [name, rest @ ..] if is(name, NonTerminal::FunctionName) => {
                mark(name, Class::Function, false);
                if let [colons, less, _types, greater, _lparen, _arguments, _rparen] = rest {
                    unmark_leaves([colons, less, greater], highlights);
                }
            }
            _ => {}
        },
        _ => {}
    }
    let in_body = in_body || *node == NonTerminal::Declaration;
    for child in children {
        names(child, in_body, highlights);
    }
}

/// Removes the highlights of the tokens among `children`.
fn unmark_leaves<'a, 't: 'a>(
    children: impl IntoIterator<Item = &'a SyntaxTree<'t>>,
    highlights: &mut BTreeMap<usize, Highlight<'t>>,
) {
    for child in children {
        if let SyntaxTree::Leaf(token) = child {
            highlights.remove(&token.text.start());
        }
    }
}

/// Whether `tree` is a node of `kind`.
fn is(tree: &SyntaxTree, kind: NonTerminal) -> bool {
    matches!(tree, SyntaxTree::Node(node, _) if *node == kind)
}
