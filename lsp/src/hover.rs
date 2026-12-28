//! What a name is, shown as the editor's pointer rests on it. For now, a function's: the signature
//! and doc of each of its declarations, and the file it's in, if it isn't this one.

use crate::declared::{declarations, name_at};
use crate::position::range;
use lsp_types::{Hover, HoverContents, MarkupContent, MarkupKind, Position};
use std::collections::HashMap;

/// What's at `position` of the file `uri`, one of `documents`; `None` where there's nothing to say.
pub fn hover(uri: &str, documents: &HashMap<String, String>, position: Position) -> Option<Hover> {
    let text = documents.get(uri)?;
    let (name, name_text) = name_at(text, position)?;
    let sections: Vec<String> = declarations(&name, documents)
        .into_iter()
        .map(|declared| {
            let here = declared.uri.as_ref().is_some_and(|other| other.as_str() == uri);
            let from = if here { String::new() } else { format!("\n\n*{}*", declared.file) };
            let doc = declared.doc.as_deref().unwrap_or_default();
            format!("```oakdb\n{}\n```\n{doc}{from}", declared.signature)
        })
        .collect();
    if sections.is_empty() {
        return None;
    }
    Some(Hover {
        contents: HoverContents::Markup(MarkupContent {
            kind: MarkupKind::Markdown,
            value: sections.join("\n\n---\n\n"),
        }),
        range: Some(range(name_text)),
    })
}
