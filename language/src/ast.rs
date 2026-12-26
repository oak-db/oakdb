//! Builds the AST from the parse tree, roughly in the order of `build/grammar.rs`: statements here,
//! values in `expr`, function declarations in `declaration`.

mod declaration;
mod expr;

use crate::error::{Error, ErrorKind};
use crate::parser::SyntaxTree;
use crate::schema::{
    BytesType, Codecs, ColumnSchema, ColumnType, Compression, Packer, Storage, Transform,
};
use crate::symbols::{NonTerminal, Token};
use crate::syntax::{
    self, Declaration, Frame, FrameStart, FrameUnit, Join, Name, Projection, Query, SelectItem,
    TableReference, WindowSpec,
};
use crate::tokenizer::LocatedToken;
use crate::types::{DataType, TimeUnit};
use expr::{build_expr, build_expr_list, build_literal};
use std::num::NonZeroU32;

/// A parsed statement or declaration.
pub(crate) enum Parsed<'t> {
    Statement(syntax::Statement<'t>),
    Declaration(Declaration<'t>),
}

/// Builds the statement or declaration in `tree`.
///
/// `Start ::= Statement | Declaration`
///
/// # Errors
/// If a literal in it is out of range.
pub(crate) fn build<'t>(tree: &SyntaxTree<'t>) -> Result<Parsed<'t>, Error<'t>> {
    Ok(match tree {
        SyntaxTree::Node(NonTerminal::Declaration, _) => {
            Parsed::Declaration(declaration::build_declaration(tree)?)
        }
        _ => Parsed::Statement(build_statement(tree)?),
    })
}

/// `Statement ::= SelectStatement | ExplainStatement | InsertStatement | ...`
fn build_statement<'t>(tree: &SyntaxTree<'t>) -> Result<syntax::Statement<'t>, Error<'t>> {
    use syntax::StatementKind;
    let [statement] = children(tree, NonTerminal::Statement) else {
        malformed(NonTerminal::Statement);
    };
    let SyntaxTree::Node(kind, parts) = statement else {
        malformed(NonTerminal::Statement);
    };
    let kind = match (kind, parts.as_slice()) {
        (NonTerminal::SelectStatement, _) => StatementKind::Select(build_select(statement)?),
        (NonTerminal::ExplainStatement, [_explain, select]) => {
            StatementKind::Explain(build_select(select)?)
        }
        (NonTerminal::ExplainStatement, [_explain, _analyze, select]) => {
            StatementKind::ExplainAnalyze(build_select(select)?)
        }
        (NonTerminal::InsertStatement, _) => build_insert(statement)?,
        (NonTerminal::DeleteStatement, [_delete, _from, table, _where, filter, _semicolon]) => {
            StatementKind::Delete { table: identifier(table), filter: build_expr(filter)? }
        }
        (NonTerminal::FlushStatement, [_flush, table, _semicolon]) => {
            StatementKind::Flush { table: identifier(table) }
        }
        (NonTerminal::CreateTableStatement, _) => build_create_table(statement)?,
        (NonTerminal::DropTableStatement, [_drop, _table, table, _semicolon]) => {
            StatementKind::DropTable { table: identifier(table) }
        }
        (NonTerminal::ShowTablesStatement, _) => StatementKind::ShowTables,
        (NonTerminal::DescribeTableStatement, [_describe, _table, table, _semicolon]) => {
            StatementKind::DescribeTable { table: identifier(table) }
        }
        (NonTerminal::ShowFunctionsStatement, _) => StatementKind::ShowFunctions,
        (NonTerminal::DescribeFunctionStatement, [_describe, _function, function, _semicolon]) => {
            StatementKind::DescribeFunction { function: function_name(function) }
        }
        (NonTerminal::CreateFunctionStatement, _) => declaration::build_create_function(statement)?,
        (kind, _) => malformed(*kind),
    };
    Ok(syntax::Statement { kind, text: tree.text().expect("a statement has tokens") })
}

/// `SelectStatement ::= SELECT Projection FROM TableReference`
/// `                    JoinClause WhereClause GroupByClause WindowClause OrderByClause LimitClause ;`
fn build_select<'t>(node: &SyntaxTree<'t>) -> Result<Query<'t>, Error<'t>> {
    let [
        _select,
        projection,
        _from,
        table,
        join,
        filter,
        group_by,
        windows,
        order_by,
        limit,
        _semicolon,
    ] = children(node, NonTerminal::SelectStatement)
    else {
        malformed(NonTerminal::SelectStatement);
    };
    Ok(Query {
        table: build_table_reference(table),
        join: build_join(join)?,
        projection: build_projection(projection)?,
        filter: optional(filter, NonTerminal::WhereClause, build_expr)?,
        group_by: optional(group_by, NonTerminal::GroupByClause, build_expr_list)?
            .unwrap_or_default(),
        windows: optional(windows, NonTerminal::WindowClause, |windows| {
            list(windows, NonTerminal::NamedWindowList, build_named_window)
        })?
        .unwrap_or_default(),
        order_by: build_order_by(order_by)?,
        limit: optional(limit, NonTerminal::LimitClause, build_expr)?,
    })
}

/// `TableReference ::= Identifier [ AS Identifier ]`
fn build_table_reference<'t>(node: &SyntaxTree<'t>) -> TableReference<'t> {
    match children(node, NonTerminal::TableReference) {
        [name] => TableReference { name: identifier(name), alias: None },
        [name, _as, alias] => {
            TableReference { name: identifier(name), alias: Some(identifier(alias)) }
        }
        _ => malformed(NonTerminal::TableReference),
    }
}

/// `JoinClause ::= [ ASOF [ LEFT ] JOIN TableReference ON Expr ]`
fn build_join<'t>(node: &SyntaxTree<'t>) -> Result<Option<Box<Join<'t>>>, Error<'t>> {
    let (left, table, on) = match children(node, NonTerminal::JoinClause) {
        [] => return Ok(None),
        [_asof, _join, table, _on, on] => (false, table, on),
        [_asof, _left, _join, table, _on, on] => (true, table, on),
        _ => malformed(NonTerminal::JoinClause),
    };
    Ok(Some(Box::new(Join { table: build_table_reference(table), left, on: build_expr(on)? })))
}

/// `Projection ::= * | SelectList`
fn build_projection<'t>(node: &SyntaxTree<'t>) -> Result<Projection<'t>, Error<'t>> {
    match children(node, NonTerminal::Projection) {
        [SyntaxTree::Leaf(star)] => Ok(Projection::All(star.text)),
        [items] => Ok(Projection::Named(list(items, NonTerminal::SelectList, |item| {
            build_select_item(item)
        })?)),
        _ => malformed(NonTerminal::Projection),
    }
}

/// `SelectItem ::= Expr [ AS Identifier ]`
fn build_select_item<'t>(node: &SyntaxTree<'t>) -> Result<SelectItem<'t>, Error<'t>> {
    let (expr, alias) = match children(node, NonTerminal::SelectItem) {
        [expr] => (expr, None),
        [expr, _as, alias] => (expr, Some(identifier(alias))),
        _ => malformed(NonTerminal::SelectItem),
    };
    Ok(SelectItem { expr: build_expr(expr)?, alias })
}

/// `NamedWindow ::= Identifier AS ( WindowSpec )`
fn build_named_window<'t>(node: &SyntaxTree<'t>) -> Result<(Name<'t>, WindowSpec<'t>), Error<'t>> {
    let [name, _as, lparen, spec, rparen] = children(node, NonTerminal::NamedWindow) else {
        malformed(NonTerminal::NamedWindow);
    };
    Ok((identifier(name), build_window_spec(lparen, spec, rparen)?))
}

/// `WindowSpec ::= [ PARTITION BY ExprList OrderByClause FrameClause ]`
/// `             | ORDER BY OrderList FrameClause | Identifier FrameClause`, in its parentheses.
fn build_window_spec<'t>(
    lparen: &SyntaxTree<'t>,
    spec: &SyntaxTree<'t>,
    rparen: &SyntaxTree<'t>,
) -> Result<WindowSpec<'t>, Error<'t>> {
    let (SyntaxTree::Leaf(lparen), SyntaxTree::Leaf(rparen)) = (lparen, rparen) else {
        malformed(NonTerminal::WindowSpec);
    };
    let mut window = WindowSpec {
        base: None,
        partition_by: Vec::new(),
        order_by: Vec::new(),
        frame: None,
        text: lparen.text.to(rparen.text),
    };
    let frame = match children(spec, NonTerminal::WindowSpec) {
        [] => return Ok(window),
        [_partition, _by, partition_by, order_by, frame] => {
            window.partition_by = build_expr_list(partition_by)?;
            window.order_by = build_order_by(order_by)?;
            frame
        }
        [_order, _by, order_by, frame] => {
            window.order_by = list(order_by, NonTerminal::OrderList, build_order_item)?;
            frame
        }
        [base, frame] => {
            window.base = Some(identifier(base));
            frame
        }
        _ => malformed(NonTerminal::WindowSpec),
    };
    window.frame = build_frame(frame);
    Ok(window)
}

/// `FrameClause ::= [ FrameUnit FrameStart ] | FrameUnit BETWEEN FrameStart AND CURRENT ROW`
fn build_frame<'t>(node: &SyntaxTree<'t>) -> Option<Frame<'t>> {
    let (unit, start) = match children(node, NonTerminal::FrameClause) {
        [] => return None,
        [unit, start] | [unit, _, start, _, _, _] => (unit, start),
        _ => malformed(NonTerminal::FrameClause),
    };
    let unit = match token(unit, NonTerminal::FrameUnit).token {
        Token::Rows => FrameUnit::Rows,
        Token::Range => FrameUnit::Range,
        _ => malformed(NonTerminal::FrameUnit),
    };
    // `FrameStart ::= UNBOUNDED PRECEDING | CURRENT ROW | DecimalLiteral PRECEDING`
    // `             | DurationLiteral PRECEDING`
    let [SyntaxTree::Leaf(start), _] = children(start, NonTerminal::FrameStart) else {
        malformed(NonTerminal::FrameStart);
    };
    let start = match start.token {
        Token::Unbounded => FrameStart::Unbounded,
        Token::Current => FrameStart::CurrentRow,
        Token::DecimalLiteral | Token::DurationLiteral => {
            FrameStart::Preceding(build_literal(start))
        }
        _ => malformed(NonTerminal::FrameStart),
    };
    Some(Frame { unit, start, text: node.text().expect("a frame has tokens") })
}

/// `OrderByClause ::= [ ORDER BY OrderList ]`
fn build_order_by<'t>(node: &SyntaxTree<'t>) -> Result<Vec<syntax::OrderItem<'t>>, Error<'t>> {
    let items = optional(node, NonTerminal::OrderByClause, |items| {
        list(items, NonTerminal::OrderList, build_order_item)
    })?;
    Ok(items.unwrap_or_default())
}

/// `OrderItem ::= Expr [ ASC | DESC ]`
fn build_order_item<'t>(node: &SyntaxTree<'t>) -> Result<syntax::OrderItem<'t>, Error<'t>> {
    let (expr, descending) = match children(node, NonTerminal::OrderItem) {
        [expr] => (expr, false),
        [expr, SyntaxTree::Leaf(direction)] => (expr, direction.token == Token::Desc),
        _ => malformed(NonTerminal::OrderItem),
    };
    Ok(syntax::OrderItem { expr: build_expr(expr)?, descending })
}

/// `InsertStatement ::= INSERT INTO Identifier [ ( ColumnList ) ] VALUES TupleList ;`
fn build_insert<'t>(node: &SyntaxTree<'t>) -> Result<syntax::StatementKind<'t>, Error<'t>> {
    let (table, columns, tuples) = match children(node, NonTerminal::InsertStatement) {
        [_insert, _into, table, _values, tuples, _semicolon] => (table, None, tuples),
        [_insert, _into, table, _lparen, columns, _rparen, _values, tuples, _semicolon] => {
            let columns = list(columns, NonTerminal::ColumnList, |c| Ok(identifier(c)))?;
            (table, Some(columns), tuples)
        }
        _ => malformed(NonTerminal::InsertStatement),
    };
    // `Tuple ::= ( ExprList )`
    let rows = list(tuples, NonTerminal::TupleList, |tuple| {
        let [_lparen, values, _rparen] = children(tuple, NonTerminal::Tuple) else {
            malformed(NonTerminal::Tuple);
        };
        build_expr_list(values)
    })?;
    Ok(syntax::StatementKind::Insert { table: identifier(table), columns, rows })
}

/// `CreateTableStatement ::= CREATE TABLE Identifier ( ColumnDefList )`
/// `                         KEY Identifier StorageClause CompressClause ;`
/// `                       | CREATE TABLE Identifier ( ColumnDefList )`
/// `                         KEY ( ColumnList ) StorageClause CompressClause ;`
fn build_create_table<'t>(node: &SyntaxTree<'t>) -> Result<syntax::StatementKind<'t>, Error<'t>> {
    let parts = children(node, NonTerminal::CreateTableStatement);
    let (table, column_defs, key, storage, compression) = match parts {
        [
            _create,
            _table,
            table,
            _lparen,
            column_defs,
            _rparen,
            _key,
            key,
            storage,
            compression,
            _semi,
        ] => (table, column_defs, vec![identifier(key)], storage, compression),
        [
            _create,
            _table,
            table,
            _lparen,
            column_defs,
            _rparen,
            _key,
            _l,
            key,
            _r,
            storage,
            compression,
            _semi,
        ] => {
            let key = list(key, NonTerminal::ColumnList, |c| Ok(identifier(c)))?;
            (table, column_defs, key, storage, compression)
        }
        _ => malformed(NonTerminal::CreateTableStatement),
    };
    // `StorageClause ::= [ TABULAR | COLUMNAR ]`; the default is TABULAR.
    let storage = match children(storage, NonTerminal::StorageClause) {
        [] => Storage::Tabular,
        [SyntaxTree::Leaf(keyword)] => match keyword.token {
            Token::Tabular => Storage::Tabular,
            Token::Columnar => Storage::Columnar,
            _ => malformed(NonTerminal::StorageClause),
        },
        _ => malformed(NonTerminal::StorageClause),
    };
    Ok(syntax::StatementKind::CreateTable {
        table: identifier(table),
        columns: list(column_defs, NonTerminal::ColumnDefList, build_column_def)?,
        key,
        storage,
        compression: build_compression(compression)?.unwrap_or_default(),
    })
}

/// `ColumnDef ::= Identifier ColumnType NullableClause CodecClause ColumnCompressClause`
fn build_column_def<'t>(node: &SyntaxTree<'t>) -> Result<ColumnSchema, Error<'t>> {
    let [name, column_type, nullable, codecs, compression] = children(node, NonTerminal::ColumnDef)
    else {
        malformed(NonTerminal::ColumnDef);
    };
    // `ColumnType ::= DataType | TEXT ( DecimalLiteral ) [ INLINE ] | BLOB ( DecimalLiteral ) [ INLINE ]`
    let column_type = match children(column_type, NonTerminal::ColumnType) {
        [data_type] => ColumnType::Normal(build_data_type(data_type)),
        [SyntaxTree::Leaf(keyword), _lparen, SyntaxTree::Leaf(limit), _rparen, inline @ ..] => {
            let bytes = match keyword.token {
                Token::TypeText => BytesType::Text,
                Token::TypeBlob => BytesType::Blob,
                _ => malformed(NonTerminal::ColumnType),
            };
            let limit = limit_of(bytes.data_type(), limit)?;
            ColumnType::Limited { bytes, limit, inline: !inline.is_empty() }
        }
        _ => malformed(NonTerminal::ColumnType),
    };
    // `CodecClause ::= [ CODEC ( CodecList ) ]`
    let codecs = match children(codecs, NonTerminal::CodecClause) {
        [] => Codecs::default(),
        [_codec, _lparen, codecs, _rparen] => build_codec_list(codecs),
        _ => malformed(NonTerminal::CodecClause),
    };
    Ok(ColumnSchema {
        name: identifier(name).name,
        column_type,
        // `NullableClause ::= [ NULLABLE ]`
        nullable: !children(nullable, NonTerminal::NullableClause).is_empty(),
        codecs,
        compression: build_column_compression(compression)?,
    })
}

/// `CodecList ::= Transforms | Transforms , PackerName | PackerName`
fn build_codec_list(node: &SyntaxTree) -> Codecs {
    match children(node, NonTerminal::CodecList) {
        [packer @ SyntaxTree::Node(NonTerminal::PackerName, _)] => {
            Codecs { transforms: Vec::new(), packer: Some(build_packer(packer)) }
        }
        [transforms] => Codecs { transforms: build_transforms(transforms), packer: None },
        [transforms, _comma, packer] => {
            Codecs { transforms: build_transforms(transforms), packer: Some(build_packer(packer)) }
        }
        _ => malformed(NonTerminal::CodecList),
    }
}

/// `Transforms ::= TransformName | Transforms , TransformName`
fn build_transforms(node: &SyntaxTree) -> Vec<Transform> {
    children(node, NonTerminal::Transforms).iter().step_by(2).map(build_transform).collect()
}

/// `TransformName ::= DELTA | ZIGZAG | XOR`
fn build_transform(node: &SyntaxTree) -> Transform {
    match token(node, NonTerminal::TransformName).token {
        Token::Delta => Transform::Delta,
        Token::Zigzag => Transform::Zigzag,
        Token::Xor => Transform::Xor,
        _ => malformed(NonTerminal::TransformName),
    }
}

/// `PackerName ::= BYTE_SPLIT | RLE | BITPACK | DICTIONARY`
fn build_packer(node: &SyntaxTree) -> Packer {
    match token(node, NonTerminal::PackerName).token {
        Token::ByteSplit => Packer::ByteSplit,
        Token::Rle => Packer::Rle,
        Token::Bitpack => Packer::Bitpack,
        Token::Dictionary => Packer::Dictionary,
        _ => malformed(NonTerminal::PackerName),
    }
}

/// `ColumnCompressClause ::= [ COMPRESS Compressor | COMPRESS DEFAULT ]`: `None` for the table's.
///
/// # Errors
/// If zstd doesn't have the level.
fn build_column_compression<'t>(node: &SyntaxTree<'t>) -> Result<Option<Compression>, Error<'t>> {
    match children(node, NonTerminal::ColumnCompressClause) {
        [] | [_, SyntaxTree::Leaf(_)] => Ok(None),
        [_compress, compressor] => build_compressor(compressor).map(Some),
        _ => malformed(NonTerminal::ColumnCompressClause),
    }
}

/// `CompressClause ::= [ COMPRESS Compressor ]`
///
/// # Errors
/// If zstd doesn't have the level.
fn build_compression<'t>(node: &SyntaxTree<'t>) -> Result<Option<Compression>, Error<'t>> {
    match children(node, NonTerminal::CompressClause) {
        [] => Ok(None),
        [_compress, compressor] => build_compressor(compressor).map(Some),
        _ => malformed(NonTerminal::CompressClause),
    }
}

/// `Compressor ::= NONE | LZ4 [ ( DecimalLiteral ) ] | ZSTD [ ( DecimalLiteral ) ]`
///
/// # Errors
/// If the compressor doesn't have the level.
fn build_compressor<'t>(node: &SyntaxTree<'t>) -> Result<Compression, Error<'t>> {
    Ok(match children(node, NonTerminal::Compressor) {
        [SyntaxTree::Leaf(keyword)] => match keyword.token {
            Token::Uncompressed => Compression::None,
            Token::Lz4 => Compression::Lz4(1),
            Token::Zstd => Compression::Zstd(Compression::MAX_ZSTD_LEVEL),
            _ => malformed(NonTerminal::Compressor),
        },
        [SyntaxTree::Leaf(keyword), _lparen, SyntaxTree::Leaf(level), _rparen] => {
            let (name, max, compression): (_, _, fn(u8) -> Compression) = match keyword.token {
                Token::Lz4 => ("LZ4", Compression::MAX_LZ4_LEVEL, Compression::Lz4),
                Token::Zstd => ("ZSTD", Compression::MAX_ZSTD_LEVEL, Compression::Zstd),
                _ => malformed(NonTerminal::Compressor),
            };
            let parsed = level.text.as_str().parse().ok().filter(|level| (1..=max).contains(level));
            compression(parsed.ok_or_else(|| {
                Error::new(
                    ErrorKind::Syntax,
                    level.text,
                    format!("{name}({}): the level must be from 1 to {max}", level.text),
                )
            })?)
        }
        _ => malformed(NonTerminal::Compressor),
    })
}

/// `DataType ::= I8 | I16 | I32 | I64 | U8 | U16 | U32 | U64 | F32 | F64 | BOOL | TEXT`
/// `           | BLOB | UUID | DURATION | TIME ( TimeUnitName )`
fn build_data_type(node: &SyntaxTree) -> DataType {
    match children(node, NonTerminal::DataType) {
        [SyntaxTree::Leaf(keyword)] => match keyword.token {
            Token::TypeI8 => DataType::I8,
            Token::TypeI16 => DataType::I16,
            Token::TypeI32 => DataType::I32,
            Token::TypeI64 => DataType::I64,
            Token::TypeU8 => DataType::U8,
            Token::TypeU16 => DataType::U16,
            Token::TypeU32 => DataType::U32,
            Token::TypeU64 => DataType::U64,
            Token::TypeF32 => DataType::F32,
            Token::TypeF64 => DataType::F64,
            Token::TypeBool => DataType::Bool,
            Token::TypeText => DataType::Text,
            Token::TypeBlob => DataType::Blob,
            Token::TypeUuid => DataType::Uuid,
            Token::TypeDuration => DataType::Duration,
            _ => malformed(NonTerminal::DataType),
        },
        [_time, _lparen, unit, _rparen] => DataType::Time(time_unit_name(unit)),
        _ => malformed(NonTerminal::DataType),
    }
}

/// The limit of a `TEXT(n)` or `BLOB(n)` column, of `data_type`, in bytes.
///
/// # Errors
/// If it isn't a whole number from 1 that fits in a `u32`.
fn limit_of<'t>(data_type: DataType, limit: &LocatedToken<'t>) -> Result<NonZeroU32, Error<'t>> {
    limit.text.as_str().parse().map_err(|_| {
        Error::new(
            ErrorKind::Syntax,
            limit.text,
            format!(
                "{}({}): the limit must be a whole number of bytes, from 1 to {}",
                data_type.to_string().to_uppercase(),
                limit.text,
                u32::MAX
            ),
        )
    })
}

/// `TimeUnitName ::= D | H | M | S | MS | US | NS`
fn time_unit_name(node: &SyntaxTree) -> TimeUnit {
    match token(node, NonTerminal::TimeUnitName).token {
        Token::UnitDays => TimeUnit::Days,
        Token::UnitHours => TimeUnit::Hours,
        Token::UnitMinutes => TimeUnit::Minutes,
        Token::UnitSeconds => TimeUnit::Seconds,
        Token::UnitMilliseconds => TimeUnit::Milliseconds,
        Token::UnitMicroseconds => TimeUnit::Microseconds,
        Token::UnitNanoseconds => TimeUnit::Nanoseconds,
        _ => malformed(NonTerminal::TimeUnitName),
    }
}

/// The name in `node`, an `Identifier`: a word, or a keyword in `NAME_KEYWORDS`.
fn identifier<'t>(node: &SyntaxTree<'t>) -> Name<'t> {
    name(token(node, NonTerminal::Identifier))
}

/// A function's name, a `FunctionName`, lowercased as calls are.
fn function_name<'t>(node: &SyntaxTree<'t>) -> Name<'t> {
    let mut name = name(function_token(node));
    name.name.make_ascii_lowercase();
    name
}

/// The token of a function's name.
///
/// `FunctionName ::= Identifier | UUID`
fn function_token<'n, 't>(node: &'n SyntaxTree<'t>) -> &'n LocatedToken<'t> {
    match children(node, NonTerminal::FunctionName) {
        [SyntaxTree::Leaf(uuid)] => uuid,
        [name] => token(name, NonTerminal::Identifier),
        _ => malformed(NonTerminal::FunctionName),
    }
}

/// `token` as a name, written where it is.
fn name<'t>(token: &LocatedToken<'t>) -> Name<'t> {
    Name { name: token.text.as_str().to_string(), text: token.text }
}

/// The children of `node`, which must be a `kind`.
fn children<'n, 't>(node: &'n SyntaxTree<'t>, kind: NonTerminal) -> &'n [SyntaxTree<'t>] {
    match node {
        SyntaxTree::Node(node_kind, children) if *node_kind == kind => children,
        _ => malformed(kind),
    }
}

/// The one token of `node`, which must be a `kind` of one token.
fn token<'n, 't>(node: &'n SyntaxTree<'t>, kind: NonTerminal) -> &'n LocatedToken<'t> {
    match children(node, kind) {
        [SyntaxTree::Leaf(token)] => token,
        _ => malformed(kind),
    }
}

/// Builds each item of a list `kind`. The parser keeps lists flat (`a , b , c`), so the items are
/// every other child.
fn list<'t, T>(
    node: &SyntaxTree<'t>,
    kind: NonTerminal,
    build: impl FnMut(&SyntaxTree<'t>) -> Result<T, Error<'t>>,
) -> Result<Vec<T>, Error<'t>> {
    children(node, kind).iter().step_by(2).map(build).collect()
}

/// Builds the last child of an optional clause `kind`, as the `Expr` of `[ WHERE Expr ]`; `None`
/// if it's empty.
fn optional<'t, T>(
    node: &SyntaxTree<'t>,
    kind: NonTerminal,
    build: impl FnOnce(&SyntaxTree<'t>) -> Result<T, Error<'t>>,
) -> Result<Option<T>, Error<'t>> {
    children(node, kind).last().map(build).transpose()
}

/// Panics on a `kind` node that breaks its rule. Only a parser bug can cause it.
fn malformed(kind: NonTerminal) -> ! {
    panic!("a malformed {kind:?}, which the parser never builds")
}
