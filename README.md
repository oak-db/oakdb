# OakDB

OakDB is a database focused on time series data. Tables live in S3 or any S3-compatible store, and queries are written in a custom SQL-like language and compiled to machine code with LLVM. The engine serves statements over gRPC.

> OakDB is at an early stage. The language, the storage format and the API may still change.

## Features

- JIT-compiled queries: LLVM compiles each `SELECT` into a single native loop, optimized for the host CPU. `EXPLAIN` prints the generated assembly.
- A strongly typed, SQL-like language with unit-aware `TIME` types, from days to nanoseconds.
- Operators as functions: `a + b` is `add(a, b)`, and the standard library is written in the language itself.
- User-defined functions and aggregates, generic over type sets such as `<N: number>`, with stateful aggregates declared through `START` and `STEP`.
- S3-backed storage: immutable, zstd-compressed sstables, row-oriented or columnar, with delta encoding per column. Writes are buffered in memory until `FLUSH`.

## Run the engine

Build the image from the repository root, then run it with a bucket to store tables in:

```sh
docker build -f engine/Dockerfile -t oakdb-engine .

docker run -p 7878:7878 \
    -e AWS_REGION=us-east-1 \
    -e AWS_ACCESS_KEY_ID=... \
    -e AWS_SECRET_ACCESS_KEY=... \
    oakdb-engine --s3-bucket my-bucket
```

The engine takes these options:

| Option | Default | What it sets |
|---|---|---|
| `-h`, `--host` | `0.0.0.0` | The address to listen on |
| `-p`, `--port` | `7878` | The port to listen on |
| `--s3-bucket` | (required) | The bucket that holds the catalog and every table |
| `--s3-endpoint` | AWS S3 | An S3-compatible endpoint, such as a local MinIO or SeaweedFS |
| `--functions` | none | A folder of `.oak` function libraries, loaded at startup |

`AWS_REGION` must be set, even for a local endpoint.

## Connect with the CLI

```sh
cd cli
cargo run -- -h 127.0.0.1 -p 7878
```

The CLI reads statements until each one ends with `;`. It prints `TIME` values as dates in UTC; with `--epoch` it prints them as numbers.

## The language

```sql
CREATE TABLE trades (ts TIME(ms), symbol TEXT(8), price f64, size u32) KEY ts;

INSERT INTO trades VALUES
    (date('2024-01-15 09:30:00.250'), 'AAPL', 185.20, 100),
    (date('2024-01-15 09:30:01.500'), 'MSFT', 390.10, 50),
    (date('2024-01-15 09:31:02.000'), 'AAPL', 185.35, 200);

// Write the rows in memory to S3.
FLUSH trades;

SELECT symbol, count(), avg(price), max(price)
FROM trades
WHERE ts >= date('2024-01-15')
GROUP BY symbol
ORDER BY symbol;

// The volume of each minute: a TIME(ms) counts milliseconds.
SELECT bucket(ts, 60000) AS minute, sum(size) FROM trades GROUP BY bucket(ts, 60000);
```

`SHOW FUNCTIONS;` lists every function, and `DESCRIBE FUNCTION ...;` shows how one is declared.

You can add functions and aggregates while the engine runs. They last until it stops:

```sql
/// How far apart x's largest and smallest values are.
CREATE AGGREGATE range<N: number>(x N) -> N { max(x) - min(x) };

SELECT symbol, range(price), range(size) FROM trades GROUP BY symbol;
```

To keep functions across restarts, put their declarations in `.oak` files, and start the engine with `--functions <folder>`:

```sql
/// How far apart x's largest and smallest values are.
AGGREGATE range<N: number>(x N) -> N { max(x) - min(x) };
```

## Build from source

Each crate is its own Cargo project: `language`, `api`, `cli`, `lsp` and `engine`. Build one with `cargo build` in its folder. They need Rust 1.96 or later. The engine also needs LLVM 19, for example `llvm-19-dev` and `libpolly-19-dev` on Debian or Ubuntu.