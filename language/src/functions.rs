//! The functions a statement can call, scalars and aggregates: the standard library's (`std/`),
//! the libraries', and the temporary ones that `CREATE FUNCTION` and `CREATE AGGREGATE` make.
//!
//! ```text
//! /// The square root of x.
//! FUNCTION sqrt<F: float>(x F) -> F;
//!
//! /// The sample standard deviation of x.
//! AGGREGATE stddev<N: number>(x N) -> f64 { sqrt(variance(x)) };
//! ```
//!
//! A declaration without a body is a native and the engine computes it. Only `std/` declares natives,
//! and the engine checks at startup that it has each one. Every other function has a body, typed
//! when it's declared.
//!
//! A type variable stands for a set of types (see `types::TypeSet`), so a declaration has one
//! signature per combination, and its body must type for each.

mod add;
mod body;

use crate::error::Error;
use crate::syntax::{self, Kind, TypeExpr};
use crate::typed::{self, Aggregate, MergeInput, NoInput, StepInput, ValueInput};
use crate::types::DataType;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

/// The standard library files, as (name, text). Order matters: a body can only call functions
/// loaded before it.
pub const STD: [(&str, &str); 11] = [
    ("std/arithmetic.oak", include_str!("../std/arithmetic.oak")),
    ("std/bits.oak", include_str!("../std/bits.oak")),
    ("std/compare.oak", include_str!("../std/compare.oak")),
    ("std/math.oak", include_str!("../std/math.oak")),
    ("std/logic.oak", include_str!("../std/logic.oak")),
    ("std/text.oak", include_str!("../std/text.oak")),
    ("std/blob.oak", include_str!("../std/blob.oak")),
    ("std/calendar.oak", include_str!("../std/calendar.oak")),
    ("std/uuid.oak", include_str!("../std/uuid.oak")),
    ("std/cast.oak", include_str!("../std/cast.oak")),
    ("std/aggregate.oak", include_str!("../std/aggregate.oak")),
];

/// Every function, by name.
#[derive(Debug, Clone)]
pub struct Functions {
    by_name: HashMap<String, Overloads>,
}

impl Functions {
    /// The standard library's functions, then each of `libraries`', a file's name and text, in
    /// order.
    ///
    /// # Errors
    /// If a file isn't written as the grammar says, or one of its declarations breaks a rule (see
    /// `add`). The message names where in it.
    pub fn load(libraries: &[(String, String)]) -> Result<Self, Error<'_>> {
        let mut functions = Functions { by_name: HashMap::new() };
        let std = STD.iter().map(|&(name, text)| (Origin::Std(name), name, text));
        let libraries = libraries
            .iter()
            .map(|(name, text)| (Origin::Library(name.clone()), name.as_str(), text.as_str()));
        for (origin, name, text) in std.chain(libraries) {
            for declaration in crate::parse_declarations(syntax::Source::File { name, text })? {
                let overloads = add::overloads(&functions, &origin, &declaration)?;
                functions.insert(declaration.name.name, overloads);
            }
        }
        Ok(functions)
    }

    /// The overloads of a `CREATE FUNCTION`'s name, with its versions added. `insert` adds them.
    ///
    /// # Errors
    /// If `declaration` breaks a rule (see `add`).
    pub fn created<'t>(
        &self,
        declaration: &syntax::Declaration<'t>,
    ) -> Result<Overloads, Error<'t>> {
        add::overloads(self, &Origin::Created, declaration)
    }

    /// Adds `overloads`, which `created` made from these functions, or replaces the ones of `name`.
    pub fn insert(&mut self, name: String, overloads: Overloads) {
        self.by_name.insert(name, overloads);
    }

    /// The function called `name`, in lowercase, if there's one.
    #[must_use]
    pub fn overloads(&self, name: &str) -> Option<&Overloads> {
        self.by_name.get(name)
    }

    /// The versions of the function called `name`, in lowercase; none if there's no such function.
    #[must_use]
    pub fn get(&self, name: &str) -> &[Function] {
        self.by_name.get(name).map_or(&[], Overloads::versions)
    }

    /// Every function, by name.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Overloads)> {
        self.by_name.iter().map(|(name, overloads)| (name.as_str(), overloads))
    }

    /// The version of the function called `name` for `signature`, if it has one.
    #[must_use]
    pub fn version(&self, name: &str, signature: &Signature) -> Option<&Function> {
        self.get(name).iter().find(|function| function.signature == *signature)
    }

    /// Whether what `aggregate` comes to over two groups can be merged: it and every aggregate it's
    /// computed from have a `MERGE`.
    pub(crate) fn merges(&self, aggregate: &Aggregate) -> bool {
        let version = self.version(&aggregate.function, &aggregate.signature);
        match version.and_then(|version| version.body.as_ref()) {
            Some(Body::Aggregate { value, condition }) => {
                let mut merges = |inner: &Aggregate| self.merges(inner);
                value.all_inputs(&mut merges)
                    && condition.as_ref().is_none_or(|condition| condition.all_inputs(&mut merges))
            }
            Some(Body::Accumulator { step, merge: Some(merge), .. }) => {
                // Its own value is there too.
                let merges = |inner: &Aggregate| {
                    (&inner.function, &inner.signature)
                        == (&aggregate.function, &aggregate.signature)
                        || self.merges(inner)
                };
                merge.all_inputs(&mut |input| merges(&input.aggregate))
                    && step.all_inputs(&mut |input| match input {
                        StepInput::Parameter(_) => true,
                        StepInput::Aggregate(inner) => merges(inner),
                    })
            }
            _ => false,
        }
    }

    /// Whether the function called `name`, in lowercase, is an aggregate.
    pub(crate) fn is_aggregate(&self, name: &str) -> bool {
        self.by_name.get(name).is_some_and(|overloads| overloads.kind == Kind::Aggregate)
    }
}

/// Every version of one function: all from one origin, and of one kind (see `add`).
#[derive(Debug, Clone)]
pub struct Overloads {
    kind: Kind,
    origin: Origin,
    versions: Vec<Function>,
}

impl Overloads {
    #[must_use]
    pub fn kind(&self) -> Kind {
        self.kind
    }

    #[must_use]
    pub fn origin(&self) -> &Origin {
        &self.origin
    }

    #[must_use]
    pub fn versions(&self) -> &[Function] {
        &self.versions
    }

    /// Its declarations' descriptions, in order, each once: a declaration has a version per
    /// signature.
    #[must_use]
    pub fn descriptions(&self) -> Vec<&Description> {
        let mut descriptions: Vec<&Arc<Description>> =
            self.versions.iter().map(|version| &version.description).collect();
        descriptions.dedup_by(|a, b| Arc::ptr_eq(a, b));
        descriptions.into_iter().map(|description| &**description).collect()
    }
}

/// One version of a function, for each signature of its declaration.
#[derive(Debug, Clone)]
pub struct Function {
    pub signature: Signature,
    /// Shared by every version of the same declaration.
    pub description: Arc<Description>,
    /// What a call computes; `None` for a native function.
    pub body: Option<Body>,
    /// Whether a `FUNCTION`'s body can be `NULL` even if no argument is.
    pub gives_null: bool,
    /// Whether a `FUNCTION`'s body can be `NULL` if its arguments are.
    pub passes_null: bool,
}

impl Function {
    /// Whether the engine computes it: it's declared without a body.
    #[must_use]
    pub fn is_native(&self) -> bool {
        self.body.is_none()
    }
}

/// A function's version typed body.
#[derive(Debug, Clone)]
pub enum Body {
    /// A `FUNCTION`'s `{ value }`.
    Function(typed::Expr<ValueInput>),
    /// An `AGGREGATE`'s `{ value [WHEN condition] }`, of other aggregates.
    /// `NULL` unless `condition` holds.
    Aggregate { value: typed::Expr<Aggregate>, condition: Option<typed::Expr<Aggregate>> },
    /// `{ START start STEP step MERGE merge EMPTY empty }`: its value after the group's first row,
    /// after each later row, of two groups, and over no rows.
    Accumulator {
        start: typed::Expr<ValueInput>,
        step: typed::Expr<StepInput>,
        merge: Option<Box<typed::Expr<MergeInput>>>,
        empty: Option<Box<typed::Expr<NoInput>>>,
    },
}

/// A function's declaration, as `SHOW FUNCTIONS` and `DESCRIBE FUNCTION` tell it.
#[derive(Debug)]
pub struct Description {
    /// As written, as `AGGREGATE stddev<N: number>(x N) -> f64 { sqrt(variance(x)) };`.
    pub text: String,
    /// Its doc comment; `None` if it has none.
    pub doc: Option<String>,
}

/// Where a declaration comes from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Origin {
    /// A standard library file, by name, as `std/math.oak`.
    Std(&'static str),
    /// A library file, by name.
    Library(String),
    /// A `CREATE FUNCTION`. Its function lasts until the engine stops.
    Created,
}

impl Origin {
    /// Whether it may declare natives, which the engine computes: only the standard library may.
    #[must_use]
    pub fn may_be_native(&self) -> bool {
        matches!(self, Origin::Std(_))
    }
}

impl fmt::Display for Origin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Origin::Std(name) => f.write_str(name),
            Origin::Library(name) => f.write_str(name),
            Origin::Created => f.write_str("created"),
        }
    }
}

impl Description {
    /// What `SHOW FUNCTIONS` and `DESCRIBE FUNCTION` need of `declaration`.
    fn new(declaration: &syntax::Declaration) -> Self {
        Description { text: declaration.text.to_string(), doc: declaration.doc.clone() }
    }
}

/// What a function takes and returns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Signature {
    /// The types of its declaration's type variables, in order: what `cast::<i64, f32>(x)` names.
    pub types: Vec<DataType>,
    pub parameters: Vec<Parameter>,
    /// Whether the last parameter repeats (e.g. `least(a, b, c)`).
    pub variadic: bool,
    pub result: DataType,
}

impl Signature {
    /// Every signature of `declaration`: one per combination of its type variables' types, in
    /// order.
    pub(crate) fn all_of(declaration: &syntax::Declaration) -> Vec<Signature> {
        let mut combinations = vec![Vec::new()];
        for generic in &declaration.generics {
            combinations = combinations
                .iter()
                .flat_map(|types| generic.types.iter().map(|&t| [types.as_slice(), &[t]].concat()))
                .collect();
        }
        combinations
            .into_iter()
            .map(|types| Signature {
                parameters: declaration
                    .parameters
                    .iter()
                    .map(|p| Parameter {
                        data_type: bind(declaration, &p.type_expr, &types),
                        constant: p.constant,
                    })
                    .collect(),
                variadic: declaration.variadic,
                result: bind(declaration, &declaration.result, &types),
                types,
            })
            .collect()
    }

    /// Whether a call couldn't tell it from `other`: they take the same parameter types, repeat
    /// alike, and return the same type. Unlike `==`, it doesn't compare the type variables' types
    /// or which parameters are constant.
    #[must_use]
    pub fn conflicts(&self, other: &Signature) -> bool {
        self.result == other.result
            && self.variadic == other.variadic
            && self
                .parameters
                .iter()
                .map(|p| p.data_type)
                .eq(other.parameters.iter().map(|p| p.data_type))
    }

    /// The parameter for argument `i`. Past the end, the last if it repeats, else `None`.
    #[must_use]
    pub fn parameter(&self, i: usize) -> Option<&Parameter> {
        match self.parameters.get(i) {
            None if self.variadic => self.parameters.last(),
            parameter => parameter,
        }
    }
}

/// The type `type_expr` stands for, where `types[i]` is the `i`-th type variable's: of
/// `<A: number, B: number>`, `B` is `types[1]`.
fn bind(declaration: &syntax::Declaration, type_expr: &TypeExpr, types: &[DataType]) -> DataType {
    match type_expr {
        TypeExpr::Type(data_type) => *data_type,
        TypeExpr::Variable(name) => {
            let i = declaration.generics.iter().position(|generic| generic.name.name == name.name);
            types[i.expect("`check::declaration` passed only declared type variables")]
        }
    }
}

/// A parameter of a signature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Parameter {
    pub data_type: DataType,
    /// Whether its argument must be the same for every row (e.g. `quantile`'s `q`).
    pub constant: bool,
}

#[cfg(test)]
mod tests {
    use super::Functions;

    /// The standard library loads: each file parses, and each declaration's body types.
    #[test]
    fn standard_library_loads() {
        if let Err(error) = Functions::load(&[]) {
            panic!("{error}");
        }
    }
}
