//! The engine's gRPC service. Each RPC runs against the engine's state.

use crate::error::ExecuteError;
use crate::interpreter::{self, EngineState, MAX_RESULT_BYTES, Outcome};
use api::engine::v1 as proto;
use futures_util::FutureExt;
use futures_util::stream::{self, BoxStream, StreamExt};
use language::typed;
use prost::Message;
use proto::direct_insert_response::Outcome as DirectInsertOutcome;
use proto::engine_service_server::EngineService;
use proto::execute_statement_response::Outcome as StatementOutcome;
use proto::execute_statement_streaming_response::Outcome as StreamingOutcome;
use proto::statement_result::Body;
use proto::{
    DirectInsertRequest, DirectInsertResponse, ExecuteStatementRequest, ExecuteStatementResponse,
    ExecuteStatementStreamingRequest, ExecuteStatementStreamingResponse, RowSet, StatementResult,
    Statistics,
};
use std::any::Any;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;
use tonic::{Request, Response, Status};

/// Batches a stream may queue before it waits for a slow client.
const STREAM_BUFFER: usize = 4;

/// The engine, served over gRPC.
pub struct Engine {
    pub state: Arc<EngineState>,
}

#[tonic::async_trait]
impl EngineService for Engine {
    async fn execute_statement(
        &self,
        request: Request<ExecuteStatementRequest>,
    ) -> Result<Response<ExecuteStatementResponse>, Status> {
        let started = Instant::now();
        let input = request.into_inner().statement;
        let outcome = match caught(Box::pin(run(&input, &self.state))).await {
            Ok(outcome) => StatementOutcome::Result(result(outcome, started)),
            Err(e) => StatementOutcome::Error(e.into()),
        };
        let mut response = ExecuteStatementResponse { outcome: Some(outcome) };
        // A SELECT checks its size while scanning; this covers every other statement.
        if response.encoded_len() > MAX_RESULT_BYTES {
            response.outcome =
                Some(StatementOutcome::Error(ExecuteError::result_too_large().into()));
        }
        Ok(Response::new(response))
    }

    type ExecuteStatementStreamingStream =
        BoxStream<'static, Result<ExecuteStatementStreamingResponse, Status>>;

    async fn execute_statement_streaming(
        &self,
        request: Request<ExecuteStatementStreamingRequest>,
    ) -> Result<Response<Self::ExecuteStatementStreamingStream>, Status> {
        let started = Instant::now();
        let input = request.into_inner().statement;
        let (tx, mut rx) = mpsc::channel(STREAM_BUFFER);
        let state = Arc::clone(&self.state);
        // The statement borrows the text, so the task parses it itself.
        tokio::spawn(async move {
            if let Err(e) = caught(Box::pin(stream(&input, started, &state, &tx))).await {
                // Sending fails only once the client has gone.
                let _ = tx.send(Err(e)).await;
            }
        });
        let responses = stream::poll_fn(move |cx| rx.poll_recv(cx)).map(|result| {
            let outcome = match result {
                Ok(result) => StreamingOutcome::Result(result),
                Err(e) => StreamingOutcome::Error(e.into()),
            };
            Ok(ExecuteStatementStreamingResponse { outcome: Some(outcome) })
        });
        Ok(Response::new(Box::pin(responses)))
    }

    async fn direct_insert(
        &self,
        request: Request<DirectInsertRequest>,
    ) -> Result<Response<DirectInsertResponse>, Status> {
        let started = Instant::now();
        let DirectInsertRequest { table, rows } = request.into_inner();
        let RowSet { schema, batch } = rows.unwrap_or_default();
        let inserted = caught(interpreter::direct_insert(&table, schema, batch, &self.state));
        let outcome = match inserted.await {
            Ok(rows_affected) => {
                DirectInsertOutcome::Statistics(statistics(started, rows_affected, 0))
            }
            Err(e) => DirectInsertOutcome::Error(e.into()),
        };
        Ok(Response::new(DirectInsertResponse { outcome: Some(outcome) }))
    }
}

/// Parses, analyses and runs one statement.
async fn run(input: &str, state: &EngineState) -> Result<Outcome, ExecuteError> {
    let statement = interpreter::parse(input)?;
    let (analysed, context) = interpreter::analyze(&statement, state).await?;
    interpreter::execute(analysed, &context, state).await
}

/// Runs one statement, started at `started`, and sends its result to `tx`: a `SELECT`'s batch by
/// batch, any other's in one message. The last message has the statistics.
///
/// # Errors
/// Why it failed, for the caller to send last.
async fn stream(
    input: &str,
    started: Instant,
    state: &EngineState,
    tx: &mpsc::Sender<Result<StatementResult, ExecuteError>>,
) -> Result<(), ExecuteError> {
    let statement = interpreter::parse(input)?;
    let (analysed, context) = interpreter::analyze(&statement, state).await?;
    let result = match analysed {
        typed::Statement::Select(query) => {
            let stream = interpreter::stream_select(&query, &context, tx).await?;
            let statistics = statistics(started, 0, stream.rows());
            stream.finish(statistics).await;
            return Ok(());
        }
        statement => result(interpreter::execute(statement, &context, state).await?, started),
    };
    // Sending fails only once the client has gone.
    let _ = tx.send(Ok(result)).await;
    Ok(())
}

/// `running`, with a panic in it turned into an `Internal` error, so the client is told.
async fn caught<T>(
    running: impl Future<Output = Result<T, ExecuteError>>,
) -> Result<T, ExecuteError> {
    AssertUnwindSafe(running).catch_unwind().await.unwrap_or_else(|payload| {
        Err(ExecuteError::internal("execute", format!("panicked: {}", panic_message(payload))))
    })
}

/// The statistics of a statement, started at `started`, that wrote `rows_affected` rows and
/// returned `rows_returned`.
fn statistics(started: Instant, rows_affected: u64, rows_returned: u64) -> Statistics {
    // A u64 of nanoseconds holds hundreds of years.
    let elapsed_nanos = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    Statistics { rows_affected, rows_returned, elapsed_nanos }
}

/// `outcome`, of a statement started at `started`, as a one-message result.
fn result(outcome: Outcome, started: Instant) -> StatementResult {
    let statistics = statistics(started, outcome.rows_affected(), outcome.rows_returned());
    let body = match outcome {
        Outcome::Ran { .. } => None,
        Outcome::Rows(rows) => Some(Body::Rows(rows)),
        Outcome::Text(text) => Some(Body::Text(text)),
    };
    StatementResult { body, statistics: Some(statistics) }
}

/// What a task panicked with, if it was a message.
fn panic_message(payload: Box<dyn Any + Send>) -> String {
    match payload.downcast::<String>() {
        Ok(message) => *message,
        Err(payload) => payload
            .downcast_ref::<&str>()
            .map_or_else(|| "a value that isn't a message".to_string(), ToString::to_string),
    }
}
