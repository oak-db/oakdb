//! `lsp`, the language server of the engine's language, which an editor runs to understand its
//! files. It answers from the `language` crate, so it reads a file as the engine does. It says what
//! each stretch of a file is, for the editor to color it (see `semantic`); what a function is, as
//! the pointer rests on its name (see `hover`); and where it's declared, to go to (see
//! `definition`).
//!
//! It speaks LSP over its standard input and output, and keeps the text of each file the editor
//! has open, which the editor sends whole as it changes.

mod declared;
mod definition;
mod hover;
mod position;
mod semantic;

use lsp_server::{Connection, ErrorCode, Message, Notification, Request, Response};
use lsp_types::notification::{
    DidChangeTextDocument, DidCloseTextDocument, DidOpenTextDocument, Notification as _,
};
use lsp_types::request::{GotoDefinition, HoverRequest, Request as _, SemanticTokensFullRequest};
use lsp_types::{
    DidChangeTextDocumentParams, DidCloseTextDocumentParams, DidOpenTextDocumentParams,
    GotoDefinitionParams, HoverParams, HoverProviderCapability, OneOf, SemanticTokens,
    SemanticTokensFullOptions, SemanticTokensOptions, SemanticTokensParams,
    SemanticTokensServerCapabilities, ServerCapabilities, TextDocumentSyncCapability,
    TextDocumentSyncKind,
};
use std::collections::HashMap;
use std::process::ExitCode;

fn main() -> ExitCode {
    let (connection, threads) = Connection::stdio();
    let served = serve(&connection);
    // Its end of the channels closes, so the threads that read and write stdio end too.
    drop(connection);
    let joined = threads.join().map_err(|e| e.to_string());
    match served.and(joined) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Serves `connection`'s editor until it shuts the server down, or goes.
///
/// # Errors
/// If the editor breaks the protocol, or can't be written to.
fn serve(connection: &Connection) -> Result<(), String> {
    let capabilities = ServerCapabilities {
        text_document_sync: Some(TextDocumentSyncCapability::Kind(TextDocumentSyncKind::FULL)),
        hover_provider: Some(HoverProviderCapability::Simple(true)),
        definition_provider: Some(OneOf::Left(true)),
        semantic_tokens_provider: Some(SemanticTokensServerCapabilities::SemanticTokensOptions(
            SemanticTokensOptions {
                legend: semantic::legend(),
                full: Some(SemanticTokensFullOptions::Bool(true)),
                ..SemanticTokensOptions::default()
            },
        )),
        ..ServerCapabilities::default()
    };
    let capabilities = serde_json::to_value(capabilities).expect("capabilities serialize");
    connection.initialize(capabilities).map_err(|e| e.to_string())?;

    // Each open file's text, by its URI.
    let mut documents: HashMap<String, String> = HashMap::new();
    for message in &connection.receiver {
        match message {
            Message::Request(request) => {
                if connection.handle_shutdown(&request).map_err(|e| e.to_string())? {
                    return Ok(());
                }
                let response = respond(request, &documents);
                connection.sender.send(response.into()).map_err(|e| e.to_string())?;
            }
            Message::Notification(notification) => notified(notification, &mut documents),
            // It asks the editor nothing, so there's nothing for a response to answer.
            Message::Response(_) => {}
        }
    }
    Ok(())
}

/// The answer to `request`, about one of `documents`.
fn respond(request: Request, documents: &HashMap<String, String>) -> Response {
    match request.method.as_str() {
        SemanticTokensFullRequest::METHOD => {
            match serde_json::from_value::<SemanticTokensParams>(request.params) {
                Ok(params) => {
                    // A file that isn't open, the editor hasn't sent: it has nothing to color.
                    let text = documents.get(params.text_document.uri.as_str());
                    let data = semantic::tokens(text.map_or("", String::as_str));
                    Response::new_ok(request.id, SemanticTokens { result_id: None, data })
                }
                Err(e) => {
                    Response::new_err(request.id, ErrorCode::InvalidParams as i32, e.to_string())
                }
            }
        }
        HoverRequest::METHOD => match serde_json::from_value::<HoverParams>(request.params) {
            Ok(params) => {
                let at = params.text_document_position_params;
                let hover = hover::hover(at.text_document.uri.as_str(), documents, at.position);
                Response::new_ok(request.id, hover)
            }
            Err(e) => Response::new_err(request.id, ErrorCode::InvalidParams as i32, e.to_string()),
        },
        GotoDefinition::METHOD => {
            match serde_json::from_value::<GotoDefinitionParams>(request.params) {
                Ok(params) => {
                    let at = params.text_document_position_params;
                    let uri = at.text_document.uri.as_str();
                    Response::new_ok(
                        request.id,
                        definition::definition(uri, documents, at.position),
                    )
                }
                Err(e) => {
                    Response::new_err(request.id, ErrorCode::InvalidParams as i32, e.to_string())
                }
            }
        }
        method => Response::new_err(
            request.id,
            ErrorCode::MethodNotFound as i32,
            format!("{method} isn't served"),
        ),
    }
}

/// Keeps `documents` as `notification` says they are: opened, changed, or closed. One it doesn't
/// read, or that isn't as LSP says, changes nothing.
fn notified(notification: Notification, documents: &mut HashMap<String, String>) {
    match notification.method.as_str() {
        DidOpenTextDocument::METHOD => {
            if let Ok(params) =
                serde_json::from_value::<DidOpenTextDocumentParams>(notification.params)
            {
                let document = params.text_document;
                documents.insert(document.uri.as_str().to_string(), document.text);
            }
        }
        DidChangeTextDocument::METHOD => {
            if let Ok(params) =
                serde_json::from_value::<DidChangeTextDocumentParams>(notification.params)
                // It's sent whole (`TextDocumentSyncKind::FULL`), so the last change is the text.
                && let Some(change) = params.content_changes.into_iter().last()
            {
                documents.insert(params.text_document.uri.as_str().to_string(), change.text);
            }
        }
        DidCloseTextDocument::METHOD => {
            if let Ok(params) =
                serde_json::from_value::<DidCloseTextDocumentParams>(notification.params)
            {
                documents.remove(params.text_document.uri.as_str());
            }
        }
        _ => {}
    }
}
