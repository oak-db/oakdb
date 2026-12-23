//! Adding a declaration to `Functions`, by five rules:
//! 1. a name belongs to one origin, which may add more versions of it;
//! 2. a name has one kind, scalar or aggregate;
//! 3. only the standard library declares natives, which the engine computes;
//! 4. a name's versions have distinct signatures (see `Signature::conflicts`);
//! 5. a name has at most `MAX_VERSIONS` versions.
//!
//! Each body is typed against the functions added before it.

use super::{Body, Description, Function, Functions, Origin, Overloads, Signature, body};
use crate::check;
use crate::error::{Error, ErrorKind};
use crate::syntax::{self, Definition};
use std::sync::Arc;

/// The most versions a function can have. A declaration has one version per combination of its
/// type variables' types, and each version's body is typed on its own, so the limit keeps a
/// `CREATE FUNCTION` quick. The standard library's `cast` has the most, 149.
const MAX_VERSIONS: usize = 1024;

/// The overloads of `declaration`'s name in `functions`, with one more version per signature of
/// `declaration`, from `origin`.
///
/// # Errors
/// If it breaks a rule, its names or type variables are wrong (see `check::declaration`), or its
/// body doesn't type for one of its signatures.
pub(super) fn overloads<'t>(
    functions: &Functions,
    origin: &Origin,
    declaration: &syntax::Declaration<'t>,
) -> Result<Overloads, Error<'t>> {
    check::declaration(declaration)?;
    let name = &declaration.name.name;
    if let Some(overloads) = functions.by_name.get(name) {
        overloads.admits(origin, declaration)?;
    }
    let combinations = declaration
        .generics
        .iter()
        .fold(1, |n: usize, generic| n.saturating_mul(generic.types.len()));
    let versions = functions.get(name).len().saturating_add(combinations);
    if versions > MAX_VERSIONS {
        return Err(Error::new(
            ErrorKind::Invalid,
            declaration.signature,
            format!(
                "{name} would have {versions} versions, one per combination of its type \
                 variables' types: a function has at most {MAX_VERSIONS}"
            ),
        ));
    }
    match declaration.definition {
        Definition::Native if !origin.may_be_native() => {
            return Err(Error::new(
                ErrorKind::Invalid,
                declaration.name.text,
                format!(
                    "{name} has no body: only the standard library declares functions without \
                     one, as the engine computes those itself; give it one, as in {} {{ ... }};",
                    declaration.signature
                ),
            ));
        }
        Definition::Native => {}
        _ => check::body(functions, declaration)?,
    }
    // All typed before any is added, so that no version's body calls another.
    let bodies = Signature::all_of(declaration)
        .into_iter()
        .map(|signature| {
            let body = body::typed(functions, declaration, &signature)?;
            Ok((signature, body))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut overloads = functions.by_name.get(name).cloned().unwrap_or_else(|| Overloads {
        kind: declaration.kind,
        origin: origin.clone(),
        versions: Vec::new(),
    });
    let description = Arc::new(Description::new(declaration));
    for (signature, body) in bodies {
        let can_be_null = |arguments: bool| {
            matches!(&body, Some(Body::Function(value))
                if value.can_be_null(functions, &|_| arguments))
        };
        let (gives_null, passes_null) = (can_be_null(false), can_be_null(true));
        let description = Arc::clone(&description);
        overloads
            .add(declaration, Function { signature, description, body, gives_null, passes_null })?;
    }
    Ok(overloads)
}

impl Overloads {
    /// Checks `declaration`, from `origin`, may add versions: by rules 1 and 2.
    fn admits<'t>(
        &self,
        origin: &Origin,
        declaration: &syntax::Declaration<'t>,
    ) -> Result<(), Error<'t>> {
        let name = &declaration.name.name;
        if self.origin != *origin {
            return Err(Error::new(
                ErrorKind::FunctionAlreadyExists,
                declaration.name.text,
                format!(
                    "{name} is declared in {} already: there's one function of each name",
                    self.origin
                ),
            ));
        }
        if self.kind != declaration.kind {
            return Err(Error::new(
                ErrorKind::Invalid,
                declaration.name.text,
                format!("{name} is declared both {} and {}", self.kind, declaration.kind),
            ));
        }
        Ok(())
    }

    /// Adds `function`, a version `declaration` declares, by rule 4.
    fn add<'t>(
        &mut self,
        declaration: &syntax::Declaration<'t>,
        function: Function,
    ) -> Result<(), Error<'t>> {
        let signature = &function.signature;
        if self.versions.iter().any(|version| version.signature.conflicts(signature)) {
            let types: Vec<String> =
                signature.parameters.iter().map(|p| p.data_type.to_string()).collect();
            return Err(Error::new(
                ErrorKind::Invalid,
                declaration.name.text,
                format!(
                    "{}({}) -> {} is declared twice",
                    declaration.name.name,
                    types.join(", "),
                    signature.result
                ),
            ));
        }
        self.versions.push(function);
        Ok(())
    }
}
