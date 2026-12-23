//! Builds values: `ExprList` down to `Factor`. Every operator becomes a call of its function.

use super::{
    build_data_type, build_window_spec, children, function_token, identifier, list, malformed,
    optional, token,
};
use crate::duration;
use crate::error::{Error, ErrorKind};
use crate::parser::{MAX_DEPTH, SyntaxTree};
use crate::symbols::{NonTerminal, Token};
use crate::syntax::{self, ExprKind, Over, Text, Window};
use crate::types::DataType;

/// `ExprList ::= Expr | ExprList , Expr`
pub(super) fn build_expr_list<'t>(
    node: &SyntaxTree<'t>,
) -> Result<Vec<syntax::Expr<'t>>, Error<'t>> {
    list(node, NonTerminal::ExprList, build_expr)
}

/// `Expr ::= Conjunction | Expr OR Conjunction`
pub(super) fn build_expr<'t>(node: &SyntaxTree<'t>) -> Result<syntax::Expr<'t>, Error<'t>> {
    operations(node, NonTerminal::Expr, build_conjunction)
}

/// `Conjunction ::= Negation | Conjunction AND Negation`
fn build_conjunction<'t>(node: &SyntaxTree<'t>) -> Result<syntax::Expr<'t>, Error<'t>> {
    operations(node, NonTerminal::Conjunction, build_negation)
}

/// `Negation ::= Comparison | NOT Negation`
fn build_negation<'t>(node: &SyntaxTree<'t>) -> Result<syntax::Expr<'t>, Error<'t>> {
    match children(node, NonTerminal::Negation) {
        [comparison] => build_comparison(comparison),
        [SyntaxTree::Leaf(not), negation] => {
            let value = build_negation(negation)?;
            let text = not.text.to(value.text);
            Ok(call("logical_not", Vec::new(), vec![value], text))
        }
        _ => malformed(NonTerminal::Negation),
    }
}

/// `Comparison ::= Bitwise | Bitwise CompareOp Bitwise`
/// `             | Bitwise IS NULL | Bitwise IS NOT NULL`
fn build_comparison<'t>(node: &SyntaxTree<'t>) -> Result<syntax::Expr<'t>, Error<'t>> {
    match children(node, NonTerminal::Comparison) {
        [value] => build_bitwise(value),
        [value, SyntaxTree::Leaf(is), .., SyntaxTree::Leaf(null)] if is.token == Token::Is => {
            let value = build_bitwise(value)?;
            let text = value.text.to(null.text);
            let is_null = call("is_null", Vec::new(), vec![value], text);
            let negated = children(node, NonTerminal::Comparison).len() == 4;
            Ok(if negated { call("logical_not", Vec::new(), vec![is_null], text) } else { is_null })
        }
        [left, op, right] => {
            // `CompareOp ::= < | <= | > | >= | = | !=`
            let function = match token(op, NonTerminal::CompareOp).token {
                Token::Less => "less_than",
                Token::LessEqual => "less_or_equal",
                Token::Greater => "greater_than",
                Token::GreaterEqual => "greater_or_equal",
                Token::Equal => "equal",
                Token::NotEqual => "not_equal",
                _ => malformed(NonTerminal::CompareOp),
            };
            let (left, right) = (build_bitwise(left)?, build_bitwise(right)?);
            let text = left.text.to(right.text);
            Ok(call(function, Vec::new(), vec![left, right], text))
        }
        _ => malformed(NonTerminal::Comparison),
    }
}

/// `Bitwise ::= Sum | Bitwise & Sum | Bitwise '|' Sum | Bitwise # Sum`
/// `          | Bitwise << Sum | Bitwise >> Sum`
fn build_bitwise<'t>(node: &SyntaxTree<'t>) -> Result<syntax::Expr<'t>, Error<'t>> {
    operations(node, NonTerminal::Bitwise, build_sum)
}

/// `Sum ::= Product | Sum + Product | Sum - Product`
fn build_sum<'t>(node: &SyntaxTree<'t>) -> Result<syntax::Expr<'t>, Error<'t>> {
    operations(node, NonTerminal::Sum, build_product)
}

/// `Product ::= Unary | Product * Unary | Product / Unary | Product % Unary`
fn build_product<'t>(node: &SyntaxTree<'t>) -> Result<syntax::Expr<'t>, Error<'t>> {
    operations(node, NonTerminal::Product, build_unary)
}

/// `Unary ::= Power | - Unary`. A `-` comes after a `^`, as in math: `-2 ^ 2` is `-(2 ^ 2)`.
fn build_unary<'t>(node: &SyntaxTree<'t>) -> Result<syntax::Expr<'t>, Error<'t>> {
    match children(node, NonTerminal::Unary) {
        [power] => build_power(power),
        [SyntaxTree::Leaf(minus), unary] => {
            let value = build_unary(unary)?;
            let text = minus.text.to(value.text);
            Ok(call("negate", Vec::new(), vec![value], text))
        }
        _ => malformed(NonTerminal::Unary),
    }
}

/// `Power ::= Factor | Factor ^ Unary`, grouped from the right: `a ^ b ^ c` is `a ^ (b ^ c)`.
fn build_power<'t>(node: &SyntaxTree<'t>) -> Result<syntax::Expr<'t>, Error<'t>> {
    match children(node, NonTerminal::Power) {
        [factor] => build_factor(factor),
        [base, _caret, exponent] => {
            let (base, exponent) = (build_factor(base)?, build_unary(exponent)?);
            let text = base.text.to(exponent.text);
            Ok(call("pow", Vec::new(), vec![base, exponent], text))
        }
        _ => malformed(NonTerminal::Power),
    }
}

/// `Factor ::= DecimalLiteral | FloatLiteral | BinaryLiteral | OctalLiteral | HexLiteral`
/// `         | DurationLiteral | StringLiteral | TRUE | FALSE | NULL`
/// `         | Identifier                    -- a column`
/// `         | FunctionName ( Arguments )    -- a function`
/// `         | FunctionName ( Arguments ) OVER Window`
/// `         | FunctionName :: < TypeList > ( Arguments )`
/// `         | ( Expr )`
/// `         | ( DataType ) Factor           -- a cast`
/// `         | Identifier . Identifier [ ( Arguments ) ]`
fn build_factor<'t>(node: &SyntaxTree<'t>) -> Result<syntax::Expr<'t>, Error<'t>> {
    match children(node, NonTerminal::Factor) {
        [SyntaxTree::Leaf(literal)] => {
            let text = literal.text.as_str();
            let kind = match literal.token {
                Token::DecimalLiteral => ExprKind::DecimalLiteral(text.to_string()),
                Token::FloatLiteral => ExprKind::FloatLiteral(text.to_string()),
                // Without their prefix.
                Token::BinaryLiteral => ExprKind::BinaryLiteral(text[2..].to_string()),
                Token::OctalLiteral => ExprKind::OctalLiteral(text[2..].to_string()),
                Token::HexLiteral => ExprKind::HexLiteral(text[2..].to_string()),
                Token::DurationLiteral => {
                    let count = text.trim_end_matches(|c: char| c.is_ascii_alphabetic());
                    let unit = duration::unit(&text[count.len()..]);
                    let unit = unit.expect("the tokenizer takes only units");
                    ExprKind::DurationLiteral { count: count.to_string(), unit }
                }
                // Without its quotes.
                Token::StringLiteral => {
                    ExprKind::StringLiteral(text[1..text.len() - 1].to_string())
                }
                Token::True => ExprKind::BoolLiteral(true),
                Token::False => ExprKind::BoolLiteral(false),
                Token::Null => ExprKind::NullLiteral,
                _ => malformed(NonTerminal::Factor),
            };
            Ok(syntax::Expr { kind, text: literal.text })
        }
        [column] => {
            let name = token(column, NonTerminal::Identifier);
            Ok(syntax::Expr {
                kind: ExprKind::Column(name.text.as_str().to_string()),
                text: name.text,
            })
        }
        [qualifier, SyntaxTree::Leaf(dot), name, called @ ..] if dot.token == Token::Dot => {
            let qualifier = token(qualifier, NonTerminal::Identifier);
            let name = token(name, NonTerminal::Identifier);
            let value = match called {
                [] => syntax::Expr {
                    kind: ExprKind::Column(name.text.as_str().to_string()),
                    text: name.text,
                },
                [_lparen, arguments, SyntaxTree::Leaf(rparen)] => call(
                    name.text.as_str(),
                    Vec::new(),
                    build_arguments(arguments)?,
                    name.text.to(rparen.text),
                ),
                _ => malformed(NonTerminal::Factor),
            };
            let text = qualifier.text.to(value.text);
            let qualifier = qualifier.text.as_str().to_string();
            let kind = ExprKind::Qualified { qualifier, value: Box::new(value) };
            Ok(syntax::Expr { kind, text })
        }
        [function @ SyntaxTree::Node(..), _lparen, arguments, SyntaxTree::Leaf(rparen)] => {
            let name = function_token(function);
            let arguments = build_arguments(arguments)?;
            Ok(call(name.text.as_str(), Vec::new(), arguments, name.text.to(rparen.text)))
        }
        // `Window ::= Identifier | ( WindowSpec )`
        [function, _lparen, arguments, _rparen, SyntaxTree::Leaf(_over), window] => {
            let name = function_token(function);
            let end = window.text().expect("a window has tokens");
            let window = match children(window, NonTerminal::Window) {
                [name] => Window::Named(identifier(name)),
                [lparen, spec, rparen] => Window::Spec(build_window_spec(lparen, spec, rparen)?),
                _ => malformed(NonTerminal::Window),
            };
            let function = name.text.as_str().to_ascii_lowercase();
            let over = Over { function, arguments: build_arguments(arguments)?, window };
            Ok(syntax::Expr { kind: ExprKind::Over(Box::new(over)), text: name.text.to(end) })
        }
        [
            function,
            _colons,
            _less,
            types,
            _greater,
            _lparen,
            arguments,
            SyntaxTree::Leaf(rparen),
        ] => {
            let name = function_token(function);
            let types = list(types, NonTerminal::TypeList, |t| Ok(build_data_type(t)))?;
            let arguments = build_arguments(arguments)?;
            Ok(call(name.text.as_str(), types, arguments, name.text.to(rparen.text)))
        }
        // Parentheses stay in the text, so errors quote `(a + b)`.
        [SyntaxTree::Leaf(lparen), value, SyntaxTree::Leaf(rparen)] => {
            let value = build_expr(value)?;
            Ok(syntax::Expr { kind: value.kind, text: lparen.text.to(rparen.text) })
        }
        // `(i64) x` is `cast::<i64>(x)`.
        [SyntaxTree::Leaf(lparen), to, _rparen, value] => {
            let to = build_data_type(to);
            let value = build_factor(value)?;
            let text = lparen.text.to(value.text);
            Ok(call("cast", vec![to], vec![value], text))
        }
        _ => malformed(NonTerminal::Factor),
    }
}

/// `Arguments ::= [ ExprList ]`
fn build_arguments<'t>(node: &SyntaxTree<'t>) -> Result<Vec<syntax::Expr<'t>>, Error<'t>> {
    let arguments = optional(node, NonTerminal::Arguments, build_expr_list)?;
    Ok(arguments.unwrap_or_default())
}

/// Builds a chain `a op b op c` as calls grouped from the left: `a - b - c` is `(a - b) - c`.
fn operations<'t>(
    node: &SyntaxTree<'t>,
    kind: NonTerminal,
    build: fn(&SyntaxTree<'t>) -> Result<syntax::Expr<'t>, Error<'t>>,
) -> Result<syntax::Expr<'t>, Error<'t>> {
    let [first, rest @ ..] = children(node, kind) else {
        malformed(kind);
    };
    let mut expr = build(first)?;
    // The parser keeps chains flat, so it can't limit their depth. Check it here.
    let mut deepest = depth(&expr);
    for operation in rest.chunks(2) {
        let [SyntaxTree::Leaf(op), operand] = operation else {
            malformed(kind);
        };
        let function = match op.token {
            Token::Or => "logical_or",
            Token::And => "logical_and",
            Token::Ampersand => "bitwise_and",
            Token::Pipe => "bitwise_or",
            Token::Hash => "bitwise_xor",
            Token::LessLess => "shift_left",
            Token::GreaterGreater => "shift_right",
            Token::Plus => "add",
            Token::Minus => "subtract",
            Token::Star => "multiply",
            Token::Slash => "divide",
            Token::Percent => "remainder",
            _ => malformed(kind),
        };
        let right = build(operand)?;
        let text = expr.text.to(right.text);
        deepest = deepest.max(depth(&right)) + 1;
        if deepest > MAX_DEPTH {
            return Err(Error::new(
                ErrorKind::Syntax,
                text,
                format!("it's nested too deeply: past {MAX_DEPTH}"),
            ));
        }
        expr = call(function, Vec::new(), vec![expr, right], text);
    }
    Ok(expr)
}

/// How many levels deep `expr` goes: 1 for a column or a literal. It uses a stack, not recursion,
/// so a deep value can't overflow.
fn depth(expr: &syntax::Expr) -> usize {
    let mut deepest = 0;
    let mut next = vec![(expr, 1)];
    while let Some((expr, level)) = next.pop() {
        deepest = deepest.max(level);
        next.extend(expr.operands().iter().map(|operand| (operand, level + 1)));
    }
    deepest
}

/// A call of `function`, lowercased, as in `sum(a)` or `now::<time(s)>()`.
fn call<'t>(
    function: &str,
    types: Vec<DataType>,
    arguments: Vec<syntax::Expr<'t>>,
    text: Text<'t>,
) -> syntax::Expr<'t> {
    let function = function.to_ascii_lowercase();
    syntax::Expr { kind: ExprKind::Call { function, types, arguments }, text }
}
