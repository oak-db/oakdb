//! The grammar of a statement, which a client sends, or a declaration of a function, which a file
//! the engine loads as it starts has, which the parse table is built from.
//!
//! It's the grammar of one: a text of many is parsed one after another, each ending where the next
//! token can't go on with it (see `parser::parse`).
//!
//! `[ x ]` is an optional `x`, and `a | b` is either `a` or `b`.
//!
//! ```text
//! Start                ::= Statement | Declaration
//! Statement            ::= SelectStatement | ExplainStatement | InsertStatement
//!                        | DeleteStatement | FlushStatement | CreateTableStatement
//!                        | DropTableStatement | ShowTablesStatement | DescribeTableStatement
//!                        | ShowFunctionsStatement | DescribeFunctionStatement
//!                        | CreateFunctionStatement
//!
//! SelectStatement      ::= SELECT Projection FROM TableReference JoinClause WhereClause GroupByClause WindowClause OrderByClause LimitClause ;
//! ExplainStatement     ::= EXPLAIN [ ANALYZE ] SelectStatement
//! Projection           ::= * | SelectList
//! SelectList           ::= SelectItem | SelectList , SelectItem
//! SelectItem           ::= Expr [ AS Identifier ]
//!
//! TableReference       ::= Identifier [ AS Identifier ]
//! JoinClause           ::= [ ASOF [ LEFT ] JOIN TableReference ON Expr ]
//! WhereClause          ::= [ WHERE Expr ]
//! GroupByClause        ::= [ GROUP BY ExprList ]
//! WindowClause         ::= [ WINDOW NamedWindowList ]
//! NamedWindowList      ::= NamedWindow | NamedWindowList , NamedWindow
//! NamedWindow          ::= Identifier AS ( WindowSpec )
//! WindowSpec           ::= [ PARTITION BY ExprList OrderByClause FrameClause ]
//!                        | ORDER BY OrderList FrameClause
//!                        | Identifier FrameClause        -- one that WINDOW names
//! FrameClause          ::= [ FrameUnit FrameStart ]
//!                        | FrameUnit BETWEEN FrameStart AND CURRENT ROW
//! FrameUnit            ::= ROWS | RANGE
//! FrameStart           ::= UNBOUNDED PRECEDING | CURRENT ROW
//!                        | DecimalLiteral PRECEDING | DurationLiteral PRECEDING
//! OrderByClause        ::= [ ORDER BY OrderList ]
//! LimitClause          ::= [ LIMIT Expr ]
//! OrderList            ::= OrderItem | OrderList , OrderItem
//! OrderItem            ::= Expr [ ASC | DESC ]
//!
//! InsertStatement      ::= INSERT INTO Identifier [ ( ColumnList ) ] VALUES TupleList ;
//! ColumnList           ::= Identifier | ColumnList , Identifier
//! TupleList            ::= Tuple | TupleList , Tuple
//! Tuple                ::= ( ExprList )
//! DeleteStatement      ::= DELETE FROM Identifier WHERE Expr ;
//! FlushStatement       ::= FLUSH Identifier ;
//!
//! CreateTableStatement ::= CREATE TABLE Identifier ( ColumnDefList ) KEY Identifier StorageClause CompressClause ;
//!                        | CREATE TABLE Identifier ( ColumnDefList ) KEY ( ColumnList ) StorageClause CompressClause ;
//! StorageClause        ::= [ TABULAR | COLUMNAR ]
//! ColumnDefList        ::= ColumnDef | ColumnDefList , ColumnDef
//! ColumnDef            ::= Identifier ColumnType NullableClause CodecClause ColumnCompressClause
//! NullableClause       ::= [ NULLABLE ]
//! CodecClause          ::= [ CODEC ( CodecList ) ]
//! CodecList            ::= Transforms | Transforms , PackerName | PackerName
//! Transforms           ::= TransformName | Transforms , TransformName
//! TransformName        ::= DELTA | ZIGZAG | XOR
//! PackerName           ::= BYTE_SPLIT | RLE | BITPACK | DICTIONARY
//! CompressClause       ::= [ COMPRESS Compressor ]
//! ColumnCompressClause ::= [ COMPRESS Compressor | COMPRESS DEFAULT ]   -- DEFAULT: the table's
//! Compressor           ::= NONE | LZ4 [ ( DecimalLiteral ) ] | ZSTD [ ( DecimalLiteral ) ]
//!                                                       -- LZ4's level from 1 to 12, zstd's to 22
//! ColumnType           ::= DataType
//!                        | TEXT ( DecimalLiteral ) [ INLINE ]   -- a TEXT of at most n bytes
//!                        | BLOB ( DecimalLiteral ) [ INLINE ]   -- a BLOB of at most n bytes
//! DataType             ::= I8 | I16 | I32 | I64 | U8 | U16 | U32 | U64 | F32 | F64 | BOOL | TEXT
//!                        | BLOB | UUID | DURATION | TIME ( TimeUnitName )
//! TimeUnitName         ::= D | H | M | S | MS | US | NS
//!
//! DropTableStatement   ::= DROP TABLE Identifier ;
//! ShowTablesStatement  ::= SHOW TABLES ;
//! DescribeTableStatement    ::= DESCRIBE TABLE Identifier ;
//! ShowFunctionsStatement    ::= SHOW FUNCTIONS ;
//! DescribeFunctionStatement ::= DESCRIBE FUNCTION FunctionName ;
//! CreateFunctionStatement   ::= CREATE Declaration
//!
//! -- A function's declaration (see `src/functions.rs`), of a file the engine loads as it starts:
//! -- a scalar function's, or an aggregate's. One with no body is of a function the engine
//! -- computes, which only the standard library declares.
//! Declaration          ::= DeclarationKind FunctionSignature ;
//!                        | DeclarationKind FunctionSignature { Body } ;
//! DeclarationKind      ::= FUNCTION | AGGREGATE
//! Body                 ::= Expr [ WHEN Expr ]   -- computed from its parameters, or other aggregates
//!                        | START Expr STEP Expr MergeClause EmptyClause   -- an aggregate's own value
//! MergeClause          ::= [ MERGE Expr ]
//! EmptyClause          ::= [ EMPTY Expr ]
//! FunctionSignature    ::= FunctionName Generics ( Parameters ) -> TypeExpr
//! FunctionName         ::= Identifier | UUID   -- uuid('...') makes one
//! Generics             ::= [ < GenericList > ]
//! GenericList          ::= Generic | GenericList , Generic
//! Generic              ::= Identifier : TypeSet   -- a type variable, as T
//! TypeSet              ::= TypeSetItem | TypeSet '|' TypeSetItem
//! TypeSetItem          ::= DataType | TypeSetName   -- a type, or a named set of them
//! TypeSetName          ::= SIGNED | UNSIGNED | INTEGER | FLOAT | NUMBER | TIME | STRING
//!                        | ORDERED | ANY
//! Parameters           ::= [ ParameterList [ ... ] ]   -- `...`: the last one repeats
//! ParameterList        ::= Parameter | ParameterList , Parameter
//! Parameter            ::= Identifier [ CONST ] TypeExpr
//! TypeExpr             ::= DataType | Identifier   -- a type, or a type variable
//!
//! ExprList             ::= Expr | ExprList , Expr
//! -- Operators lower down are applied first: a + b * c is a + (b * c).
//! Expr                 ::= Conjunction | Expr OR Conjunction
//! Conjunction          ::= Negation | Conjunction AND Negation
//! Negation             ::= Comparison | NOT Negation
//! Comparison           ::= Bitwise | Bitwise CompareOp Bitwise
//!                        | Bitwise IS NULL | Bitwise IS NOT NULL
//! CompareOp            ::= < | <= | > | >= | = | !=
//! Bitwise              ::= Sum | Bitwise & Sum | Bitwise '|' Sum | Bitwise # Sum
//!                        | Bitwise << Sum | Bitwise >> Sum
//! Sum                  ::= Product | Sum + Product | Sum - Product
//! Product              ::= Unary | Product * Unary | Product / Unary | Product % Unary
//! Unary                ::= Power | - Unary   -- -2 ^ 2 is -(2 ^ 2), as in math
//! Power                ::= Factor | Factor ^ Unary
//! Factor               ::= DecimalLiteral | FloatLiteral | BinaryLiteral | OctalLiteral
//!                        | HexLiteral | DurationLiteral | StringLiteral | TRUE | FALSE | NULL
//!                        | Identifier                    -- a column
//!                        | FunctionName ( Arguments )    -- a function
//!                        | FunctionName ( Arguments ) OVER Window
//!                        | FunctionName :: < TypeList > ( Arguments )
//!                                                        -- a function, of these types
//!                        | ( Expr )
//!                        | ( DataType ) Factor           -- a cast
//!                        | Identifier . Identifier       -- a table's column, or in a MERGE, an
//!                        | Identifier . Identifier ( Arguments )   -- aggregate of LEFT or RIGHT
//! TypeList             ::= DataType | TypeList , DataType
//! Arguments            ::= [ ExprList ]
//! Window               ::= Identifier | ( WindowSpec )
//!
//! DecimalLiteral       ::= [0-9]+
//! FloatLiteral         ::= [0-9]+\.[0-9]+
//! BinaryLiteral        ::= 0b[01]+
//! OctalLiteral         ::= 0o[0-7]+
//! HexLiteral           ::= 0x[0-9a-fA-F]+
//! DurationLiteral      ::= [0-9]+(d|h|m|s|ms|us|ns)
//! StringLiteral        ::= '[^']*'
//! Word                 ::= [a-zA-Z_][a-zA-Z0-9_]*
//! Identifier           ::= Word
//!                        | D | H | M | S | MS | US | NS
//!                        | ASOF | JOIN | ON | WINDOW | PARTITION | OVER | ROWS | RANGE | BETWEEN
//!                        | UNBOUNDED | PRECEDING | CURRENT | ROW
//!                        | KEY | INLINE | NULLABLE | ASC | DESC | IS
//!                        | CODEC | DELTA | ZIGZAG | XOR | BYTE_SPLIT | RLE | BITPACK | DICTIONARY
//!                        | COMPRESS | NONE | LZ4 | ZSTD | DEFAULT
//!                        | FUNCTION | AGGREGATE | FUNCTIONS | CONST
//!                        | STEP | MERGE | EMPTY | WHEN | LEFT | RIGHT
//!                        | SIGNED | UNSIGNED | INTEGER | FLOAT | NUMBER | STRING | ORDERED | ANY
//! ```

use crate::symbols::{NAME_KEYWORDS, NonTerminal, Token};

pub(super) type Terminal = Token;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Symbol {
    Terminal(Terminal),
    NonTerminal(NonTerminal),
}

/// One grammar rule, `lhs ::= rhs` (e.g. `Sum ::= Sum + Product`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Production {
    pub lhs: NonTerminal,
    pub rhs: Vec<Symbol>,
}

/// `lhs ::= rhs`.
fn rule<const N: usize>(lhs: NonTerminal, rhs: [Symbol; N]) -> Production {
    Production { lhs, rhs: rhs.into() }
}

/// Every production of the grammar.
#[allow(clippy::too_many_lines)]
pub(super) fn productions() -> Vec<Production> {
    // The grammar names nearly every variant of both enums.
    #[allow(clippy::enum_glob_use)]
    use NonTerminal::*;
    use Symbol::{NonTerminal as NT, Terminal as T};
    #[allow(clippy::enum_glob_use)]
    use Token::*;

    let mut productions = vec![
        rule(NonTerminal::Start, [NT(Statement)]),
        rule(NonTerminal::Start, [NT(Declaration)]),
        rule(Statement, [NT(SelectStatement)]),
        rule(Statement, [NT(ExplainStatement)]),
        rule(Statement, [NT(InsertStatement)]),
        rule(Statement, [NT(DeleteStatement)]),
        rule(Statement, [NT(FlushStatement)]),
        rule(Statement, [NT(CreateTableStatement)]),
        rule(Statement, [NT(DropTableStatement)]),
        rule(Statement, [NT(ShowTablesStatement)]),
        rule(Statement, [NT(DescribeTableStatement)]),
        rule(Statement, [NT(ShowFunctionsStatement)]),
        rule(Statement, [NT(DescribeFunctionStatement)]),
        rule(Statement, [NT(CreateFunctionStatement)]),
        rule(
            SelectStatement,
            [
                T(Select),
                NT(Projection),
                T(From),
                NT(TableReference),
                NT(JoinClause),
                NT(WhereClause),
                NT(GroupByClause),
                NT(WindowClause),
                NT(OrderByClause),
                NT(LimitClause),
                T(Semicolon),
            ],
        ),
        rule(ExplainStatement, [T(Explain), NT(SelectStatement)]),
        rule(ExplainStatement, [T(Explain), T(Analyze), NT(SelectStatement)]),
        rule(Projection, [T(Star)]),
        rule(Projection, [NT(SelectList)]),
        rule(SelectList, [NT(SelectItem)]),
        rule(SelectList, [NT(SelectList), T(Comma), NT(SelectItem)]),
        rule(SelectItem, [NT(Expr)]),
        rule(SelectItem, [NT(Expr), T(As), NT(Identifier)]),
        rule(TableReference, [NT(Identifier)]),
        rule(TableReference, [NT(Identifier), T(As), NT(Identifier)]),
        rule(JoinClause, []),
        rule(JoinClause, [T(Asof), T(Join), NT(TableReference), T(On), NT(Expr)]),
        rule(JoinClause, [T(Asof), T(Left), T(Join), NT(TableReference), T(On), NT(Expr)]),
        rule(WhereClause, []),
        rule(WhereClause, [T(Where), NT(Expr)]),
        rule(GroupByClause, []),
        rule(GroupByClause, [T(Group), T(By), NT(ExprList)]),
        rule(WindowClause, []),
        rule(WindowClause, [T(Token::Window), NT(NamedWindowList)]),
        rule(NamedWindowList, [NT(NamedWindow)]),
        rule(NamedWindowList, [NT(NamedWindowList), T(Comma), NT(NamedWindow)]),
        rule(NamedWindow, [NT(Identifier), T(As), T(LParen), NT(WindowSpec), T(RParen)]),
        // `PARTITION` and `ROWS` can be names, so no clause that may be empty comes first.
        rule(WindowSpec, []),
        rule(WindowSpec, [T(Partition), T(By), NT(ExprList), NT(OrderByClause), NT(FrameClause)]),
        rule(WindowSpec, [T(Order), T(By), NT(OrderList), NT(FrameClause)]),
        rule(WindowSpec, [NT(Identifier), NT(FrameClause)]),
        rule(FrameClause, []),
        rule(FrameClause, [NT(FrameUnit), NT(FrameStart)]),
        rule(FrameClause, [NT(FrameUnit), T(Between), NT(FrameStart), T(And), T(Current), T(Row)]),
        rule(FrameUnit, [T(Rows)]),
        rule(FrameUnit, [T(Range)]),
        rule(FrameStart, [T(Unbounded), T(Preceding)]),
        rule(FrameStart, [T(Current), T(Row)]),
        rule(FrameStart, [T(DecimalLiteral), T(Preceding)]),
        rule(FrameStart, [T(DurationLiteral), T(Preceding)]),
        rule(OrderByClause, []),
        rule(OrderByClause, [T(Order), T(By), NT(OrderList)]),
        rule(LimitClause, []),
        rule(LimitClause, [T(Limit), NT(Expr)]),
        rule(OrderList, [NT(OrderItem)]),
        rule(OrderList, [NT(OrderList), T(Comma), NT(OrderItem)]),
        rule(OrderItem, [NT(Expr)]),
        rule(OrderItem, [NT(Expr), T(Asc)]),
        rule(OrderItem, [NT(Expr), T(Desc)]),
        rule(
            InsertStatement,
            [T(Insert), T(Into), NT(Identifier), T(Values), NT(TupleList), T(Semicolon)],
        ),
        rule(
            InsertStatement,
            [
                T(Insert),
                T(Into),
                NT(Identifier),
                T(LParen),
                NT(ColumnList),
                T(RParen),
                T(Values),
                NT(TupleList),
                T(Semicolon),
            ],
        ),
        rule(ColumnList, [NT(Identifier)]),
        rule(ColumnList, [NT(ColumnList), T(Comma), NT(Identifier)]),
        rule(TupleList, [NT(Tuple)]),
        rule(TupleList, [NT(TupleList), T(Comma), NT(Tuple)]),
        rule(Tuple, [T(LParen), NT(ExprList), T(RParen)]),
        rule(
            DeleteStatement,
            [T(Delete), T(From), NT(Identifier), T(Where), NT(Expr), T(Semicolon)],
        ),
        rule(FlushStatement, [T(Flush), NT(Identifier), T(Semicolon)]),
        rule(
            CreateTableStatement,
            [
                T(Create),
                T(Table),
                NT(Identifier),
                T(LParen),
                NT(ColumnDefList),
                T(RParen),
                T(Key),
                NT(Identifier),
                NT(StorageClause),
                NT(CompressClause),
                T(Semicolon),
            ],
        ),
        rule(
            CreateTableStatement,
            [
                T(Create),
                T(Table),
                NT(Identifier),
                T(LParen),
                NT(ColumnDefList),
                T(RParen),
                T(Key),
                T(LParen),
                NT(ColumnList),
                T(RParen),
                NT(StorageClause),
                NT(CompressClause),
                T(Semicolon),
            ],
        ),
        rule(StorageClause, []),
        rule(StorageClause, [T(Tabular)]),
        rule(StorageClause, [T(Columnar)]),
        rule(ColumnDefList, [NT(ColumnDef)]),
        rule(ColumnDefList, [NT(ColumnDefList), T(Comma), NT(ColumnDef)]),
        rule(
            ColumnDef,
            [
                NT(Identifier),
                NT(ColumnType),
                NT(NullableClause),
                NT(CodecClause),
                NT(ColumnCompressClause),
            ],
        ),
        rule(NullableClause, []),
        rule(NullableClause, [T(Nullable)]),
        rule(CodecClause, []),
        rule(CodecClause, [T(Codec), T(LParen), NT(CodecList), T(RParen)]),
        rule(CodecList, [NT(Transforms)]),
        rule(CodecList, [NT(Transforms), T(Comma), NT(PackerName)]),
        rule(CodecList, [NT(PackerName)]),
        rule(Transforms, [NT(TransformName)]),
        rule(Transforms, [NT(Transforms), T(Comma), NT(TransformName)]),
        rule(TransformName, [T(Delta)]),
        rule(TransformName, [T(Zigzag)]),
        rule(TransformName, [T(Xor)]),
        rule(PackerName, [T(ByteSplit)]),
        rule(PackerName, [T(Rle)]),
        rule(PackerName, [T(Bitpack)]),
        rule(PackerName, [T(Dictionary)]),
        rule(CompressClause, []),
        rule(CompressClause, [T(Compress), NT(Compressor)]),
        rule(ColumnCompressClause, []),
        rule(ColumnCompressClause, [T(Compress), NT(Compressor)]),
        rule(ColumnCompressClause, [T(Compress), T(TableDefault)]),
        rule(Compressor, [T(Uncompressed)]),
        rule(Compressor, [T(Lz4)]),
        rule(Compressor, [T(Lz4), T(LParen), T(DecimalLiteral), T(RParen)]),
        rule(Compressor, [T(Zstd)]),
        rule(Compressor, [T(Zstd), T(LParen), T(DecimalLiteral), T(RParen)]),
        rule(ColumnType, [NT(DataType)]),
        rule(ColumnType, [T(TypeText), T(LParen), T(DecimalLiteral), T(RParen)]),
        rule(ColumnType, [T(TypeText), T(LParen), T(DecimalLiteral), T(RParen), T(Inline)]),
        rule(ColumnType, [T(TypeBlob), T(LParen), T(DecimalLiteral), T(RParen)]),
        rule(ColumnType, [T(TypeBlob), T(LParen), T(DecimalLiteral), T(RParen), T(Inline)]),
        rule(DataType, [T(TypeI8)]),
        rule(DataType, [T(TypeI16)]),
        rule(DataType, [T(TypeI32)]),
        rule(DataType, [T(TypeI64)]),
        rule(DataType, [T(TypeU8)]),
        rule(DataType, [T(TypeU16)]),
        rule(DataType, [T(TypeU32)]),
        rule(DataType, [T(TypeU64)]),
        rule(DataType, [T(TypeF32)]),
        rule(DataType, [T(TypeF64)]),
        rule(DataType, [T(TypeBool)]),
        rule(DataType, [T(TypeTime), T(LParen), NT(TimeUnitName), T(RParen)]),
        rule(DataType, [T(TypeText)]),
        rule(DataType, [T(TypeBlob)]),
        rule(DataType, [T(TypeUuid)]),
        rule(DataType, [T(TypeDuration)]),
        rule(TimeUnitName, [T(UnitDays)]),
        rule(TimeUnitName, [T(UnitHours)]),
        rule(TimeUnitName, [T(UnitMinutes)]),
        rule(TimeUnitName, [T(UnitSeconds)]),
        rule(TimeUnitName, [T(UnitMilliseconds)]),
        rule(TimeUnitName, [T(UnitMicroseconds)]),
        rule(TimeUnitName, [T(UnitNanoseconds)]),
        rule(DropTableStatement, [T(Drop), T(Table), NT(Identifier), T(Semicolon)]),
        rule(ShowTablesStatement, [T(Show), T(Tables), T(Semicolon)]),
        rule(DescribeTableStatement, [T(Describe), T(Table), NT(Identifier), T(Semicolon)]),
        rule(ShowFunctionsStatement, [T(Show), T(Functions), T(Semicolon)]),
        rule(DescribeFunctionStatement, [T(Describe), T(Function), NT(FunctionName), T(Semicolon)]),
        rule(CreateFunctionStatement, [T(Create), NT(Declaration)]),
        rule(Declaration, [NT(DeclarationKind), NT(FunctionSignature), T(Semicolon)]),
        rule(
            Declaration,
            [
                NT(DeclarationKind),
                NT(FunctionSignature),
                T(LBrace),
                NT(Body),
                T(RBrace),
                T(Semicolon),
            ],
        ),
        rule(DeclarationKind, [T(Function)]),
        rule(DeclarationKind, [T(Aggregate)]),
        rule(Body, [NT(Expr)]),
        rule(Body, [NT(Expr), T(When), NT(Expr)]),
        rule(
            Body,
            [T(Token::Start), NT(Expr), T(Step), NT(Expr), NT(MergeClause), NT(EmptyClause)],
        ),
        rule(MergeClause, []),
        rule(MergeClause, [T(Merge), NT(Expr)]),
        rule(EmptyClause, []),
        rule(EmptyClause, [T(Empty), NT(Expr)]),
        rule(
            FunctionSignature,
            [
                NT(FunctionName),
                NT(Generics),
                T(LParen),
                NT(Parameters),
                T(RParen),
                T(Arrow),
                NT(TypeExpr),
            ],
        ),
        rule(FunctionName, [NT(Identifier)]),
        rule(FunctionName, [T(TypeUuid)]),
        rule(Generics, []),
        rule(Generics, [T(Less), NT(GenericList), T(Greater)]),
        rule(GenericList, [NT(Generic)]),
        rule(GenericList, [NT(GenericList), T(Comma), NT(Generic)]),
        rule(Generic, [NT(Identifier), T(Colon), NT(TypeSet)]),
        rule(TypeSet, [NT(TypeSetItem)]),
        rule(TypeSet, [NT(TypeSet), T(Pipe), NT(TypeSetItem)]),
        rule(TypeSetItem, [NT(DataType)]),
        rule(TypeSetItem, [NT(TypeSetName)]),
        rule(TypeSetName, [T(TypeTime)]),
        rule(TypeSetName, [T(SetSigned)]),
        rule(TypeSetName, [T(SetUnsigned)]),
        rule(TypeSetName, [T(SetInteger)]),
        rule(TypeSetName, [T(SetFloat)]),
        rule(TypeSetName, [T(SetNumber)]),
        rule(TypeSetName, [T(SetString)]),
        rule(TypeSetName, [T(SetOrdered)]),
        rule(TypeSetName, [T(SetAny)]),
        rule(Parameters, []),
        rule(Parameters, [NT(ParameterList)]),
        rule(Parameters, [NT(ParameterList), T(Ellipsis)]),
        rule(ParameterList, [NT(Parameter)]),
        rule(ParameterList, [NT(ParameterList), T(Comma), NT(Parameter)]),
        rule(Parameter, [NT(Identifier), NT(TypeExpr)]),
        rule(Parameter, [NT(Identifier), T(Const), NT(TypeExpr)]),
        rule(TypeExpr, [NT(DataType)]),
        rule(TypeExpr, [NT(Identifier)]),
        rule(ExprList, [NT(Expr)]),
        rule(ExprList, [NT(ExprList), T(Comma), NT(Expr)]),
        rule(Expr, [NT(Conjunction)]),
        rule(Expr, [NT(Expr), T(Or), NT(Conjunction)]),
        rule(Conjunction, [NT(Negation)]),
        rule(Conjunction, [NT(Conjunction), T(And), NT(Negation)]),
        rule(Negation, [NT(Comparison)]),
        rule(Negation, [T(Not), NT(Negation)]),
        rule(Comparison, [NT(Bitwise)]),
        rule(Comparison, [NT(Bitwise), NT(CompareOp), NT(Bitwise)]),
        rule(Comparison, [NT(Bitwise), T(Is), T(Null)]),
        rule(Comparison, [NT(Bitwise), T(Is), T(Not), T(Null)]),
        rule(CompareOp, [T(Less)]),
        rule(CompareOp, [T(LessEqual)]),
        rule(CompareOp, [T(Greater)]),
        rule(CompareOp, [T(GreaterEqual)]),
        rule(CompareOp, [T(Equal)]),
        rule(CompareOp, [T(NotEqual)]),
        rule(Bitwise, [NT(Sum)]),
        rule(Bitwise, [NT(Bitwise), T(Ampersand), NT(Sum)]),
        rule(Bitwise, [NT(Bitwise), T(Pipe), NT(Sum)]),
        rule(Bitwise, [NT(Bitwise), T(Hash), NT(Sum)]),
        rule(Bitwise, [NT(Bitwise), T(LessLess), NT(Sum)]),
        rule(Bitwise, [NT(Bitwise), T(GreaterGreater), NT(Sum)]),
        rule(Sum, [NT(Product)]),
        rule(Sum, [NT(Sum), T(Plus), NT(Product)]),
        rule(Sum, [NT(Sum), T(Minus), NT(Product)]),
        rule(Product, [NT(Unary)]),
        rule(Product, [NT(Product), T(Star), NT(Unary)]),
        rule(Product, [NT(Product), T(Slash), NT(Unary)]),
        rule(Product, [NT(Product), T(Percent), NT(Unary)]),
        rule(Unary, [NT(Power)]),
        rule(Unary, [T(Minus), NT(Unary)]),
        rule(Power, [NT(Factor)]),
        rule(Power, [NT(Factor), T(Caret), NT(Unary)]),
        rule(Factor, [T(DecimalLiteral)]),
        rule(Factor, [T(FloatLiteral)]),
        rule(Factor, [T(BinaryLiteral)]),
        rule(Factor, [T(OctalLiteral)]),
        rule(Factor, [T(HexLiteral)]),
        rule(Factor, [T(DurationLiteral)]),
        rule(Factor, [T(StringLiteral)]),
        rule(Factor, [T(True)]),
        rule(Factor, [T(False)]),
        rule(Factor, [T(Null)]),
        rule(Factor, [NT(Identifier)]),
        rule(Factor, [NT(FunctionName), T(LParen), NT(Arguments), T(RParen)]),
        rule(
            Factor,
            [
                NT(FunctionName),
                T(LParen),
                NT(Arguments),
                T(RParen),
                T(Over),
                NT(NonTerminal::Window),
            ],
        ),
        rule(
            Factor,
            [
                NT(FunctionName),
                T(ColonColon),
                T(Less),
                NT(TypeList),
                T(Greater),
                T(LParen),
                NT(Arguments),
                T(RParen),
            ],
        ),
        rule(Factor, [T(LParen), NT(Expr), T(RParen)]),
        rule(Factor, [T(LParen), NT(DataType), T(RParen), NT(Factor)]),
        rule(Factor, [NT(Identifier), T(Dot), NT(Identifier)]),
        rule(Factor, [NT(Identifier), T(Dot), NT(Identifier), T(LParen), NT(Arguments), T(RParen)]),
        rule(TypeList, [NT(DataType)]),
        rule(TypeList, [NT(TypeList), T(Comma), NT(DataType)]),
        rule(Arguments, []),
        rule(Arguments, [NT(ExprList)]),
        rule(NonTerminal::Window, [NT(Identifier)]),
        rule(NonTerminal::Window, [T(LParen), NT(WindowSpec), T(RParen)]),
        rule(Identifier, [T(Word)]),
    ];
    // And an `Identifier` of each keyword that can be a name.
    for &keyword in NAME_KEYWORDS {
        productions.push(rule(Identifier, [T(keyword)]));
    }
    productions
}
