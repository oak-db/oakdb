//! The aggregates the engine computes itself, which the standard library declares without a body
//! (see `jit::aggregate`); every other aggregate keeps its own value with `START` and `STEP`. The
//! only one is `quantile`, which keeps every value until the group is done, and interpolates
//! between the two nearest its `q`, as Postgres's `percentile_cont`.

use crate::jit::{Aggregate, Expr};
use language::value::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AggregateFunction {
    Quantile,
}

impl AggregateFunction {
    /// Every aggregate.
    pub(crate) const ALL: [AggregateFunction; 1] = [AggregateFunction::Quantile];

    /// What it's called.
    #[must_use]
    pub(crate) fn name(self) -> &'static str {
        match self {
            AggregateFunction::Quantile => "quantile",
        }
    }

    /// The aggregate `aggregate` calls.
    ///
    /// # Panics
    /// If the engine has none of its name, which `functions::load` made sure it does for every
    /// aggregate the standard library declares without a body.
    #[must_use]
    pub(crate) fn of(aggregate: &Aggregate) -> Self {
        let name = &aggregate.function;
        let of_name = Self::ALL.into_iter().find(|aggregate| aggregate.name() == *name);
        of_name.unwrap_or_else(|| panic!("the engine computes the aggregate {name}"))
    }
}

/// The `q` of a quantile of `arguments`, computed (see `jit::Aggregate`). NaN for a `NULL`: either way
/// the quantile is `NULL`.
pub(crate) fn quantile_q(arguments: &[Expr]) -> f64 {
    match &arguments[1] {
        Expr::Constant(Value::F64(q)) => *q,
        Expr::Null(_) => f64::NAN,
        _ => unreachable!("a quantile's q is computed before it's compiled"),
    }
}
