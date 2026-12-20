//! `cli`, an interactive REPL for the engine: it reads statements a line at a time, sends each to
//! the engine and prints its result as a table.

use api::engine::v1::ExecuteStatementStreamingRequest;
use api::engine::v1::engine_service_client::EngineServiceClient;
use api::engine::v1::execute_statement_streaming_response::Outcome;
use api::engine::v1::statement_result::Body;
use clap::Parser;
use language::ErrorKind;
use language::syntax::Source;
use language::types::DataType;
use rustyline::DefaultEditor;
use std::process::ExitCode;
use std::time::Duration;
use tonic::transport::Channel;

mod table;

use table::Header;

#[derive(Parser)]
#[command(
    name = "cli",
    about = "Interactive REPL for issuing statements to the engine",
    /* The help menu is available only with '--help' as '-h' is reserved for 'host'. */
    disable_help_flag = true
)]
struct Arguments {
    /// Engine host.
    #[arg(long, short = 'h', default_value = "127.0.0.1")]
    host: String,

    /// Engine port.
    #[arg(long, short = 'p', default_value_t = 7878)]
    port: u16,

    /// Print TIME values as seconds since 1970-01-01 UTC, not as dates.
    #[arg(long)]
    epoch: bool,

    /// Print help.
    #[arg(long, action = clap::ArgAction::Help)]
    help: Option<bool>,
}

#[tokio::main]
async fn main() -> ExitCode {
    let args = Arguments::parse();
    let endpoint = format!("{}:{}", args.host, args.port);
    let server_address = format!("http://{endpoint}");

    let client = match EngineServiceClient::connect(server_address).await {
        Ok(client) => client,
        Err(e) => {
            // The innermost cause is the one that says what went wrong. The outer layers only
            // report a transport error.
            let mut cause: &dyn std::error::Error = &e;
            while let Some(source) = cause.source() {
                cause = source;
            }
            eprintln!("error: could not connect to engine at {endpoint}: {cause}");
            return ExitCode::FAILURE;
        }
    };

    let mut editor = match DefaultEditor::new() {
        Ok(editor) => editor,
        Err(e) => {
            eprintln!("error: could not initialize the line editor: {e}");
            return ExitCode::FAILURE;
        }
    };
    repl(client, &mut editor, args.epoch).await;
    ExitCode::SUCCESS
}

/// Reads input until it ends, and runs each statement.
async fn repl(mut client: EngineServiceClient<Channel>, editor: &mut DefaultEditor, epoch: bool) {
    let mut buffer = String::new();

    loop {
        let prompt = if buffer.is_empty() { "> " } else { "  " };

        // Ctrl-C, Ctrl-D or a terminal error all end the session.
        let Ok(line) = editor.readline(prompt) else {
            break;
        };
        buffer.push_str(&line);
        buffer.push('\n');

        match buffer.trim() {
            "exit" => break,
            "clear" => {
                buffer.clear();
                // Fails only if the terminal can't be written to, which the next prompt would show.
                let _ = editor.clear_screen();
                continue;
            }
            "" => {
                buffer.clear();
                continue;
            }
            _ => {}
        }
        // Where each statement ends, as they borrow what's typed, which is taken next.
        let ends: Vec<usize> = match language::parse_statements(Source::Input(&buffer)) {
            // What's typed so far ends before its last statement does, so the next line goes on.
            Err(e) if e.kind == ErrorKind::Incomplete => continue,
            // Kept in the history too, to be fixed rather than typed again.
            Err(e) => {
                eprintln!("error: {e}");
                let _ = editor.add_history_entry(buffer.trim());
                buffer.clear();
                continue;
            }
            // Only comments so far, as a doc's lines are before the statement they're of.
            Ok(statements) if statements.is_empty() => continue,
            Ok(statements) => statements.iter().map(|statement| statement.text.end()).collect(),
        };
        let text = std::mem::take(&mut buffer);
        // A failure only leaves the input out of the history, which isn't worth ending the
        // session over.
        let _ = editor.add_history_entry(text.trim());

        // Each statement is sent alone, with the comments before it, as a `CREATE FUNCTION`'s doc
        // is.
        let mut start = 0;
        for end in ends {
            let written = text[start..end].trim().to_string();
            start = end;
            if let Err(e) = run(&mut client, written, epoch, width(editor)).await {
                eprintln!("error: {e}");
            }
        }
    }
}

/// How many columns wide the terminal is, for a table to fit; `None` if the output isn't one.
fn width(editor: &mut DefaultEditor) -> Option<usize> {
    editor.dimensions().map(|(columns, _)| usize::from(columns))
}

/// Sends `statement`, a request, and prints its reply: a result set as a table, joined from the stream's
/// batches, with how many rows it has, text as is, or `OK` for a statement that has neither, with
/// how many rows it wrote, if any; then how long it took, but for text. A `TIME` is shown as a
/// date, in UTC, unless `epoch`. A table is fitted to `width`, the terminal's (see
/// `table::render`).
///
/// On an error, rows already received are dropped: a result cut short would mislead. So is a reply
/// that ends before its `Statistics`.
async fn run(
    client: &mut EngineServiceClient<Channel>,
    statement: String,
    epoch: bool,
    width: Option<usize>,
) -> Result<(), String> {
    let request = ExecuteStatementStreamingRequest { statement };
    let response = client.execute_statement_streaming(request).await;
    let mut stream = response.map_err(|status| status.message().to_string())?.into_inner();

    let mut headers = None;
    let mut batches = Vec::new();
    let mut texted = false;
    while let Some(message) =
        stream.message().await.map_err(|status| status.message().to_string())?
    {
        let result = match message.outcome {
            Some(Outcome::Result(result)) => result,
            Some(Outcome::Error(error)) => return Err(error.message),
            None => continue,
        };
        match result.body {
            Some(Body::Rows(rows)) => {
                if let Some(schema) = rows.schema {
                    let headers_of = schema.columns.iter().map(|column| Header {
                        name: column.name.clone(),
                        shown_as: match column.data_type() {
                            Some(DataType::Time(_)) if epoch => None,
                            data_type => data_type,
                        },
                    });
                    headers = Some(headers_of.collect::<Vec<_>>());
                }
                batches.extend(rows.batch);
            }
            Some(Body::Text(text)) => {
                println!("{text}");
                texted = true;
            }
            None => {}
        }
        // Only the last part has the statistics.
        if let Some(statistics) = result.statistics {
            let took = format!(" in {:.2?}", Duration::from_nanos(statistics.elapsed_nanos));
            match (headers, statistics.rows_affected) {
                (Some(headers), _) => {
                    print!("{}", table::render(&headers, &batches, width));
                    println!("{}{took}", rows(statistics.rows_returned));
                }
                (None, _) if texted => {}
                (None, 0) => println!("OK{took}"),
                (None, written) => println!("OK, {}{took}", rows(written)),
            }
            return Ok(());
        }
    }
    Err("the reply ended before the engine finished it".to_string())
}

/// `count` rows, as `1 row` or `3 rows`.
fn rows(count: u64) -> String {
    if count == 1 { "1 row".to_string() } else { format!("{count} rows") }
}
