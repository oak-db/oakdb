//! Compares `lag` and aggregates with an `OVER` with the same computed here from each row's own
//! window, over random trades on a running engine. There are enough for the engine to run them in
//! parts, some of which start inside a symbol's.

// Every number here is one an `f64` holds.
#![allow(clippy::cast_precision_loss)]

use api::engine::v1::column::Values;
use api::engine::v1::engine_service_client::EngineServiceClient;
use api::engine::v1::{
    self as proto, direct_insert_response, execute_statement_streaming_response,
};
use proto::statement_result::Body;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::net::TcpListener;
use std::path::Path;
use std::process::{Child, Command};
use std::time::Duration;
use tonic::transport::Channel;

const TRADES: usize = 250_000;

struct Trade {
    symbol: &'static str,
    ts: u64,
    price: Option<f64>,
    size: i64,
}

#[tokio::test]
async fn windows_match_a_direct_computation() {
    let mut engine = Engine::start().await;
    let trades = trades();
    for storage in ["TABULAR", "COLUMNAR"] {
        engine
            .execute(&format!(
                "CREATE TABLE trades (symbol TEXT, ts TIME(ms), price f64 NULLABLE, size i64) \
                 KEY (symbol, ts) {storage};"
            ))
            .await;
        for trades in trades.chunks(TRADES / 3) {
            engine.insert(trades).await;
            engine.execute("FLUSH trades;").await;
        }

        let columns = engine
            .execute(
                "SELECT lag(size, 3) OVER w,
                        sum(size) OVER (w ROWS 19 PRECEDING),
                        max(size) OVER (w RANGE 2s PRECEDING),
                        sum(size) OVER (w ROWS UNBOUNDED PRECEDING),
                        count(price) OVER w,
                        avg(price) OVER (w ROWS 19 PRECEDING)
                 FROM trades WINDOW w AS (PARTITION BY symbol ORDER BY ts);",
            )
            .await;

        // The number of the first trade of the symbol, and what they come to so far.
        let (mut first, mut total, mut count) = (0, 0, 0);
        for (row, trade) in trades.iter().enumerate() {
            if trades[first].symbol != trade.symbol {
                (first, total, count) = (row, 0, 0);
            }
            total += trade.size;
            count += i64::from(trade.price.is_some());
            let lagged = (row - first >= 3).then(|| trades[row - 3].size);
            let last_20 = &trades[first.max(row.saturating_sub(19))..=row];
            let of_2s = trades[first..=row].iter().rev().take_while(|t| t.ts + 2000 >= trade.ts);
            let expected = [
                lagged,
                Some(last_20.iter().map(|t| t.size).sum()),
                of_2s.map(|t| t.size).max(),
                Some(total),
                Some(count),
            ];
            let expected = expected.map(|n| n.map(|n: i64| n as f64));
            let found: Vec<Option<f64>> = columns[..5].iter().map(|column| column[row]).collect();
            assert_eq!(found, expected, "row {row} of {storage}");

            let prices: Vec<f64> = last_20.iter().filter_map(|t| t.price).collect();
            let average = prices.iter().sum::<f64>() / prices.len() as f64;
            match columns[5][row] {
                Some(found) => assert!((found - average).abs() < 1e-9, "row {row} of {storage}"),
                None => assert!(prices.is_empty(), "row {row} of {storage}"),
            }
        }
        engine.execute("DROP TABLE trades;").await;
    }
}

/// Random trades in the order of their key: many of two symbols, and few of the others.
fn trades() -> Vec<Trade> {
    let mut random = StdRng::seed_from_u64(1);
    let mut trades = Vec::with_capacity(TRADES);
    for (symbol, count) in [
        ("AAPL", 12),
        ("BTC", 170_000),
        ("DOGE", 1),
        ("ETH", 79_000),
        ("SOL", TRADES - 170_000 - 79_000 - 13),
    ] {
        let mut ts = 0;
        for _ in 0..count {
            ts += random.random_range(1..500);
            let price = random.random_bool(0.8).then(|| random.random_range(1.0..100.0));
            trades.push(Trade { symbol, ts, price, size: random.random_range(-1000..1000) });
        }
    }
    trades
}

/// An engine of its own.
struct Engine {
    _process: Process,
    client: EngineServiceClient<Channel>,
}

/// Stopped when it's dropped.
struct Process(Child);

impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl Engine {
    async fn start() -> Self {
        let storage = Path::new(env!("CARGO_TARGET_TMPDIR")).join("windows");
        let _ = std::fs::remove_dir_all(&storage);
        std::fs::create_dir_all(&storage).expect("a folder to store tables in");
        // A free port, which the engine takes once this listener is dropped.
        let port = {
            let listener = TcpListener::bind("127.0.0.1:0").expect("a free port");
            listener.local_addr().expect("its address").port()
        };
        let process = Command::new(env!("CARGO_BIN_EXE_engine"))
            .args(["--host", "127.0.0.1", "--port", &port.to_string(), "--cache-size", "200MB"])
            .arg("--storage")
            .arg(&storage)
            .spawn()
            .expect("the engine starts");
        let process = Process(process);
        for _ in 0..100 {
            let address = format!("http://127.0.0.1:{port}");
            if let Ok(client) = EngineServiceClient::connect(address).await {
                return Engine { _process: process, client };
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        panic!("the engine doesn't answer");
    }

    /// Runs `statement`, and returns its result's columns, of numbers.
    async fn execute(&mut self, statement: &str) -> Vec<Vec<Option<f64>>> {
        let request = proto::ExecuteStatementStreamingRequest { statement: statement.to_string() };
        let mut replies =
            self.client.execute_statement_streaming(request).await.expect("a reply").into_inner();
        let mut columns: Vec<Vec<Option<f64>>> = Vec::new();
        while let Some(reply) = replies.message().await.expect("a reply") {
            let result = match reply.outcome.expect("an outcome") {
                execute_statement_streaming_response::Outcome::Result(result) => result,
                execute_statement_streaming_response::Outcome::Error(error) => {
                    panic!("{statement}: {}", error.message)
                }
            };
            let Some(Body::Rows(rows)) = result.body else { continue };
            for (i, column) in rows.batch.into_iter().flat_map(|batch| batch.columns).enumerate() {
                if columns.len() == i {
                    columns.push(Vec::new());
                }
                let mut values: Vec<Option<f64>> = match column.values.expect("values") {
                    Values::I64s(column) => {
                        column.values.into_iter().map(|n| Some(n as f64)).collect()
                    }
                    Values::F64s(column) => column.values.into_iter().map(Some).collect(),
                    other => panic!("a column of {other:?}"),
                };
                for row in column.null_rows {
                    values[row as usize] = None;
                }
                columns[i].append(&mut values);
            }
        }
        columns
    }

    async fn insert(&mut self, trades: &[Trade]) {
        let null_rows = trades.iter().enumerate().filter(|(_, trade)| trade.price.is_none());
        let columns = [
            (
                "symbol",
                Values::Strings(proto::StringColumn {
                    values: trades.iter().map(|trade| trade.symbol.to_string()).collect(),
                }),
            ),
            (
                "ts",
                Values::U64s(proto::U64Column { values: trades.iter().map(|t| t.ts).collect() }),
            ),
            (
                "price",
                Values::F64s(proto::F64Column {
                    values: trades.iter().map(|trade| trade.price.unwrap_or(0.0)).collect(),
                }),
            ),
            (
                "size",
                Values::I64s(proto::I64Column { values: trades.iter().map(|t| t.size).collect() }),
            ),
        ];
        let null_rows: Vec<u32> =
            null_rows.map(|(row, _)| u32::try_from(row).expect("few rows")).collect();
        let types = [
            proto::ColumnType::Text,
            proto::ColumnType::Time,
            proto::ColumnType::F64,
            proto::ColumnType::I64,
        ];
        let schema =
            columns.iter().zip(types).map(|((name, _), column_type)| proto::ColumnSchema {
                name: (*name).to_string(),
                r#type: column_type.into(),
                time_unit: (column_type == proto::ColumnType::Time)
                    .then(|| proto::TimeUnit::Milliseconds.into()),
            });
        let schema = proto::Schema { columns: schema.collect() };
        let columns = columns.map(|(name, values)| proto::Column {
            values: Some(values),
            null_rows: if name == "price" { null_rows.clone() } else { Vec::new() },
        });
        let rows = proto::RowSet {
            schema: Some(schema),
            batch: Some(proto::Batch { columns: columns.into() }),
        };
        let request = proto::DirectInsertRequest { table: "trades".to_string(), rows: Some(rows) };
        let reply = self.client.direct_insert(request).await.expect("a reply").into_inner();
        if let Some(direct_insert_response::Outcome::Error(error)) = reply.outcome {
            panic!("inserting: {}", error.message);
        }
    }
}
