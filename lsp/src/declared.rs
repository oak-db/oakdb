//! Where the server finds the functions a name can be: declared in the standard library, or in a
//! file the editor has open.

use crate::position::{offset, range};
use language::functions::STD;
use language::highlight::{Class, highlight};
use language::syntax::{Source, Text};
use lsp_types::{Position, Range, Uri};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;
use std::str::FromStr;

/// Where the language crate's sources are, as the server was built from them: the standard
/// library's files, as `std/math.oak`, are in it.
const LANGUAGE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../language");

/// A declaration of a function.
pub struct Declared {
    /// The file it's in, as the editor names it; `None` of a std file that isn't on disk, as where
    /// the server runs without the sources it was built from.
    pub uri: Option<Uri>,
    /// What the file is called: `std/math.oak`, or its own name.
    pub file: String,
    /// Where its name is written, in the declaration.
    pub range: Range,
    pub signature: String,
    pub doc: Option<String>,
}

/// The name of the function at `position` of `text`, in lowercase, as the language reads it, and
/// where it's written; `None` if there's no function's name there.
pub fn name_at(text: &str, position: Position) -> Option<(String, Text<'_>)> {
    let at = offset(text, position)?;
    let name = highlight(text).into_iter().find(|highlight| {
        highlight.class == Class::Function
            && (highlight.text.start()..=highlight.text.end()).contains(&at)
    })?;
    Some((name.text.as_str().to_ascii_lowercase(), name.text))
}

/// Every declaration of the function `name`: the standard library's, then those of `documents`,
/// the files the editor has open, by their URIs. A std file is read as the editor has it if it's
/// open, else as it's on disk, else as it's built in. A file that doesn't parse, as one being
/// written, declares nothing yet.
pub fn declarations(name: &str, documents: &HashMap<String, String>) -> Vec<Declared> {
    let mut found = Vec::new();
    let mut std_uris = Vec::new();
    for &(file, built_in) in &STD {
        let path = Path::new(LANGUAGE).join(file).canonicalize().ok();
        let uri = path.as_deref().and_then(file_uri);
        let open = uri.as_ref().and_then(|uri| documents.get(uri.as_str()));
        let on_disk = match (open, &path) {
            (None, Some(path)) => std::fs::read_to_string(path).ok(),
            _ => None,
        };
        let text = open.or(on_disk.as_ref()).map_or(built_in, String::as_str);
        // A text that isn't the file's on disk is nowhere to go to.
        let uri = uri.filter(|_| open.is_some() || on_disk.is_some());
        find(name, Source::File { name: file, text }, uri.as_ref(), file, &mut found);
        std_uris.extend(uri);
    }

    // In order, so the same files answer the same way.
    let mut others: Vec<(&String, &String)> = documents
        .iter()
        .filter(|(uri, _)| !std_uris.iter().any(|std| std.as_str() == uri.as_str()))
        .collect();
    others.sort();
    for (uri, text) in others {
        let file = uri.rsplit('/').next().unwrap_or(uri);
        let source = Source::File { name: file, text };
        find(name, source, Uri::from_str(uri).ok().as_ref(), file, &mut found);
    }
    found
}

/// Adds the declarations of the function `name` in `source`, the file `file`, at `uri`, to `found`.
fn find(name: &str, source: Source, uri: Option<&Uri>, file: &str, found: &mut Vec<Declared>) {
    let Ok(declarations) = language::parse_declarations(source) else { return };
    for declaration in declarations.into_iter().filter(|declaration| declaration.name.name == name)
    {
        found.push(Declared {
            uri: uri.cloned(),
            file: file.to_string(),
            range: range(declaration.name.text),
            signature: declaration.signature.to_string(),
            doc: declaration.doc,
        });
    }
}

/// The URI of the file at `path`, an absolute one, with each byte a URI can't hold as is escaped.
fn file_uri(path: &Path) -> Option<Uri> {
    let mut uri = String::from("file://");
    for byte in path.to_str()?.bytes() {
        if byte.is_ascii_alphanumeric() || b"/-._~".contains(&byte) {
            uri.push(char::from(byte));
        } else {
            write!(uri, "%{byte:02X}").expect("a String is written to");
        }
    }
    Uri::from_str(&uri).ok()
}
