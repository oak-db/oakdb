//! Where a name is declared, for the editor to go to it. For now, a function's: each of its
//! declarations.

use crate::declared::{declarations, name_at};
use lsp_types::{GotoDefinitionResponse, Location, Position};
use std::collections::HashMap;

/// Where what's at `position` of the file `uri`, one of `documents`, is declared; `None` where it's
/// nothing declared, or declared nowhere the editor can go.
pub fn definition(
    uri: &str,
    documents: &HashMap<String, String>,
    position: Position,
) -> Option<GotoDefinitionResponse> {
    let (name, _) = name_at(documents.get(uri)?, position)?;
    let locations: Vec<Location> = declarations(&name, documents)
        .into_iter()
        .filter_map(|declared| Some(Location { uri: declared.uri?, range: declared.range }))
        .collect();
    (!locations.is_empty()).then_some(GotoDefinitionResponse::Array(locations))
}
