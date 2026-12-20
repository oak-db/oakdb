//! Builds function declarations: `CREATE FUNCTION`'s and the library files'.

use super::expr::build_expr;
use super::{
    build_data_type, children, function_name, identifier, list, malformed, optional, token,
};
use crate::error::Error;
use crate::parser::SyntaxTree;
use crate::symbols::{NonTerminal, Token};
use crate::syntax::{
    self, Declaration, Definition, Generic, Kind, ParameterDeclaration, Text, TypeExpr,
};
use crate::types::{DataType, TypeSet};

/// `CreateFunctionStatement ::= CREATE Declaration`
pub(super) fn build_create_function<'t>(
    node: &SyntaxTree<'t>,
) -> Result<syntax::StatementKind<'t>, Error<'t>> {
    let [SyntaxTree::Leaf(create), declaration] =
        children(node, NonTerminal::CreateFunctionStatement)
    else {
        malformed(NonTerminal::CreateFunctionStatement);
    };
    let mut declaration = build_declaration(declaration)?;
    // The doc comment is above `CREATE`, not `FUNCTION`.
    declaration.doc = doc_comment(create.text);
    Ok(syntax::StatementKind::CreateFunction { declaration })
}

/// `Declaration ::= DeclarationKind FunctionSignature [ { Body } ] ;`
/// `FunctionSignature ::= FunctionName Generics ( Parameters ) -> TypeExpr`
pub(super) fn build_declaration<'t>(node: &SyntaxTree<'t>) -> Result<Declaration<'t>, Error<'t>> {
    let (kind, signature, definition) = match children(node, NonTerminal::Declaration) {
        [kind, signature, _semicolon] => (kind, signature, Definition::Native),
        [kind, signature, _lbrace, body, _rbrace, _semicolon] => {
            (kind, signature, build_body(body)?)
        }
        _ => malformed(NonTerminal::Declaration),
    };
    let kind = match token(kind, NonTerminal::DeclarationKind).token {
        Token::Function => Kind::Scalar,
        Token::Aggregate => Kind::Aggregate,
        _ => malformed(NonTerminal::DeclarationKind),
    };
    let [function, generics, _lparen, parameters, _rparen, _arrow, result] =
        children(signature, NonTerminal::FunctionSignature)
    else {
        malformed(NonTerminal::FunctionSignature);
    };
    // `Parameters ::= [ ParameterList [ ... ] ]`
    let (parameters, variadic) = match children(parameters, NonTerminal::Parameters) {
        [] => (Vec::new(), false),
        [parameters, ellipsis @ ..] => {
            (list(parameters, NonTerminal::ParameterList, build_parameter)?, !ellipsis.is_empty())
        }
    };
    let text = node.text().expect("a declaration has tokens");
    let declaration = Declaration {
        kind,
        name: function_name(function),
        generics: build_generics(generics)?,
        parameters,
        variadic,
        result: build_type_expr(result)?,
        definition,
        signature: signature.text().expect("a signature has tokens"),
        doc: doc_comment(text),
        text,
    };
    Ok(declaration)
}

/// `Body ::= Expr [ WHEN Expr ] | START Expr STEP Expr MergeClause EmptyClause`
fn build_body<'t>(node: &SyntaxTree<'t>) -> Result<Definition<'t>, Error<'t>> {
    Ok(match children(node, NonTerminal::Body) {
        [value] => Definition::Computed { value: build_expr(value)?, when: None },
        [value, _when, when] => {
            Definition::Computed { value: build_expr(value)?, when: Some(build_expr(when)?) }
        }
        [_start, start, _step, step, merge, empty] => Definition::Kept {
            start: build_expr(start)?,
            step: build_expr(step)?,
            merge: optional(merge, NonTerminal::MergeClause, build_expr)?.map(Box::new),
            empty: optional(empty, NonTerminal::EmptyClause, build_expr)?.map(Box::new),
        },
        _ => malformed(NonTerminal::Body),
    })
}

/// The `///` lines right above `text`, without the `/// `, joined by spaces; `None` if there
/// are none.
fn doc_comment(text: Text) -> Option<String> {
    let mut lines: Vec<&str> = text.source().text()[..text.start()]
        .trim_end()
        .lines()
        .rev()
        .map_while(|line| line.trim_start().strip_prefix("///"))
        .map(|line| line.strip_prefix(' ').unwrap_or(line).trim_end())
        .collect();
    lines.reverse();
    (!lines.is_empty()).then(|| lines.join(" "))
}

/// `Generics ::= [ < GenericList > ]`
/// `Generic ::= Identifier : TypeSet`
fn build_generics<'t>(node: &SyntaxTree<'t>) -> Result<Vec<Generic<'t>>, Error<'t>> {
    let generics = match children(node, NonTerminal::Generics) {
        [] => return Ok(Vec::new()),
        [_less, generics, _greater] => generics,
        _ => malformed(NonTerminal::Generics),
    };
    list(generics, NonTerminal::GenericList, |generic| {
        let [variable, _colon, types] = children(generic, NonTerminal::Generic) else {
            malformed(NonTerminal::Generic);
        };
        Ok(Generic { name: identifier(variable), types: build_type_set(types) })
    })
}

/// `TypeSet ::= TypeSetItem | TypeSet '|' TypeSetItem`
/// `TypeSetItem ::= DataType | TypeSetName`
///
/// Each type once, in order.
fn build_type_set(node: &SyntaxTree) -> Vec<DataType> {
    let mut types: Vec<DataType> = Vec::new();
    for item in children(node, NonTerminal::TypeSet).iter().step_by(2) {
        let item_types = match children(item, NonTerminal::TypeSetItem) {
            [data_type @ SyntaxTree::Node(NonTerminal::DataType, _)] => {
                vec![build_data_type(data_type)]
            }
            [set] => type_set(set).types().to_vec(),
            _ => malformed(NonTerminal::TypeSetItem),
        };
        for data_type in item_types {
            if !types.contains(&data_type) {
                types.push(data_type);
            }
        }
    }
    types
}

/// `TypeSetName ::= SIGNED | UNSIGNED | INTEGER | FLOAT | NUMBER | TIME | STRING | ORDERED | ANY`
fn type_set(node: &SyntaxTree) -> TypeSet {
    match token(node, NonTerminal::TypeSetName).token {
        Token::SetSigned => TypeSet::Signed,
        Token::SetUnsigned => TypeSet::Unsigned,
        Token::SetInteger => TypeSet::Integer,
        Token::SetFloat => TypeSet::Float,
        Token::SetNumber => TypeSet::Number,
        Token::TypeTime => TypeSet::Time,
        Token::SetString => TypeSet::String,
        Token::SetOrdered => TypeSet::Ordered,
        Token::SetAny => TypeSet::Any,
        _ => malformed(NonTerminal::TypeSetName),
    }
}

/// `Parameter ::= Identifier [ CONST ] TypeExpr`
fn build_parameter<'t>(node: &SyntaxTree<'t>) -> Result<ParameterDeclaration<'t>, Error<'t>> {
    let (name, constant, type_expr) = match children(node, NonTerminal::Parameter) {
        [name, type_expr] => (name, false, type_expr),
        [name, _const, type_expr] => (name, true, type_expr),
        _ => malformed(NonTerminal::Parameter),
    };
    Ok(ParameterDeclaration {
        name: identifier(name),
        type_expr: build_type_expr(type_expr)?,
        constant,
    })
}

/// `TypeExpr ::= DataType | Identifier`
fn build_type_expr<'t>(node: &SyntaxTree<'t>) -> Result<TypeExpr<'t>, Error<'t>> {
    match children(node, NonTerminal::TypeExpr) {
        [data_type @ SyntaxTree::Node(NonTerminal::DataType, _)] => {
            Ok(TypeExpr::Type(build_data_type(data_type)))
        }
        [variable] => Ok(TypeExpr::Variable(identifier(variable))),
        _ => malformed(NonTerminal::TypeExpr),
    }
}
