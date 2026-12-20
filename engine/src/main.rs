//! The database engine: a gRPC server that runs statements against tables it stores on disk
//! or in S3, compiling each `SELECT` to native code.

mod error;
mod functions;
mod interpreter;
mod jit;
mod row;
mod service;
mod storage;

use api::engine::v1::engine_service_server::EngineServiceServer;
use bytesize::ByteSize;
use clap::Parser;
use interpreter::EngineState;
use service::Engine;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use storage::{Cache, CatalogStore, ObjectStore};
use tonic::transport::Server;

#[derive(Parser)]
#[command(
    about = "Runs the database engine, serving statements over gRPC and storing tables on disk or in S3",
    long_about = "Runs the database engine, serving statements over gRPC and storing tables on disk or in S3.\n\n\
                  For S3, AWS_REGION is the bucket's region, us-east-1 by default. The credentials \
                  are AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY, or else those of the AWS \
                  machine or container it runs on.",
    // The help menu is available only with '--help' as '-h' is reserved for 'host'.
    disable_help_flag = true
)]
struct Arguments {
    /// Address to listen on.
    #[arg(long, short = 'h', default_value = "0.0.0.0")]
    host: IpAddr,

    /// Port to listen on.
    #[arg(long, short = 'p', default_value_t = 7878)]
    port: u16,

    /// Where the catalog and every table are stored: a folder, or `s3://<bucket>`.
    #[arg(long)]
    storage: String,

    /// S3-compatible endpoint to use instead of AWS S3.
    #[arg(long)]
    s3_endpoint: Option<String>,

    /// How much decompressed data to cache in memory, such as 4GB; 0 keeps only what running queries
    /// use, which may go past any size.
    #[arg(long)]
    cache_size: ByteSize,

    /// Directory of `.oak` function libraries, loaded at startup in name order.
    #[arg(long)]
    functions: Option<PathBuf>,

    /// Print help.
    #[arg(long, action = clap::ArgAction::Help)]
    help: Option<bool>,
}

/// The stack of each worker thread. Parsing and typing a statement recurse once per level of
/// nesting, up to `MAX_DEPTH`, which tokio's default of 2 MiB can't hold in a debug build.
const WORKER_STACK: usize = 16 << 20;

fn main() -> ExitCode {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_stack_size(WORKER_STACK)
        .build()
        .expect("the runtime starts");
    runtime.block_on(serve(Arguments::parse()))
}

async fn serve(args: Arguments) -> ExitCode {
    let server_address = SocketAddr::new(args.host, args.port);

    jit::init();
    // Load functions before serving, so a broken library stops startup.
    let functions = match libraries(args.functions.as_deref()) {
        Ok(libraries) => functions::load(&libraries),
        Err(e) => Err(format!("could not read the libraries of functions: {e}")),
    };
    let functions = match functions {
        Ok(functions) => functions,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let objects = match ObjectStore::open(&args.storage, args.s3_endpoint.as_deref()) {
        Ok(objects) => objects,
        Err(e) => {
            eprintln!("error: could not open the storage '{}': {e}", args.storage);
            return ExitCode::FAILURE;
        }
    };
    let cache_size = usize::try_from(args.cache_size.as_u64())
        .expect("the cache size fits this machine's addresses");
    let cache = Cache::new(cache_size);
    let catalog_store = match CatalogStore::open(objects, cache).await {
        Ok(catalog_store) => catalog_store,
        Err(e) => {
            eprintln!("error: could not open the catalog in '{}': {e}", args.storage);
            return ExitCode::FAILURE;
        }
    };

    let state = Arc::new(EngineState::open(catalog_store, functions).await);

    println!("listening for clients on {server_address}");
    let served = Server::builder()
        .add_service(EngineServiceServer::new(Engine { state }))
        .serve(server_address)
        .await;
    if let Err(e) = served {
        // The innermost cause says what went wrong; the outer ones only say "transport error".
        let mut cause: &dyn std::error::Error = &e;
        while let Some(source) = cause.source() {
            cause = source;
        }
        eprintln!("error: could not serve on {server_address}: {cause}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

/// The `.oak` files in `directory`, as (file name, text), sorted by name; none without one.
///
/// # Errors
/// If the directory or one of its files can't be read.
fn libraries(directory: Option<&Path>) -> Result<Vec<(String, String)>, String> {
    let Some(directory) = directory else { return Ok(Vec::new()) };

    let entries =
        std::fs::read_dir(directory).map_err(|e| format!("{}: {e}", directory.display()))?;
    let mut paths = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("{}: {e}", directory.display()))?;
        let path = entry.path();
        if path.extension().is_some_and(|extension| extension == "oak") {
            paths.push(path);
        }
    }
    paths.sort();

    let mut libraries = Vec::new();
    for path in paths {
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let name =
            path.file_name().expect("an entry of a directory").to_string_lossy().into_owned();
        libraries.push((name, text));
    }
    Ok(libraries)
}
