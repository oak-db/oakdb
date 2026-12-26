//! What a statement sends back to the client, as `engine.proto`'s messages.
//!
//! A result set is its schema and a batch of its rows, a column at a time. A streamed one sends the
//! schema first, then the rows in batches.

use crate::error::ExecuteError;
use api::engine::v1 as proto;
use language::types::DataType;
use language::value::{Value, ValueRef};
use prost::Message;
use prost::encoding::encoded_len_varint;
use proto::column::Values;
use proto::statement_result::Body;
use proto::{StatementResult, Statistics};
use storage::row::Row;
use tokio::sync::mpsc;

/// The most a gRPC client receives in one message by default.
const GRPC_DEFAULT_MAX_MESSAGE: usize = 4 * 1024 * 1024;

/// The most a result may take encoded to be sent whole: half a message, which leaves the rest for
/// what frames it.
pub const MAX_RESULT_BYTES: usize = GRPC_DEFAULT_MAX_MESSAGE / 2;

/// The most a streamed batch takes encoded, about: a quarter of a message, so one that passes it by
/// its last row still fits.
const MAX_BATCH_BYTES: usize = GRPC_DEFAULT_MAX_MESSAGE / 4;

/// A result's column: its name, as written or as `AS` says, and its type.
#[derive(Debug, Clone)]
pub(crate) struct ResultColumn {
    pub name: String,
    pub data_type: DataType,
}

/// The result column `name`, of `data_type`.
pub(super) fn column(name: &str, data_type: DataType) -> ResultColumn {
    ResultColumn { name: name.to_string(), data_type }
}

/// `columns` as a result's schema.
pub(super) fn schema(columns: &[ResultColumn]) -> proto::Schema {
    proto::Schema {
        columns: columns.iter().map(|c| proto::ColumnSchema::of(&c.name, c.data_type)).collect(),
    }
}

/// An empty column of `column_type`. 8- and 16-bit integers go in 32-bit columns.
fn no_values(column_type: DataType) -> Values {
    match column_type {
        DataType::I8 | DataType::I16 | DataType::I32 => Values::I32s(proto::I32Column::default()),
        DataType::U8 | DataType::U16 | DataType::U32 => Values::U32s(proto::U32Column::default()),
        DataType::I64 | DataType::Duration => Values::I64s(proto::I64Column::default()),
        DataType::U64 | DataType::Time(_) => Values::U64s(proto::U64Column::default()),
        DataType::F32 => Values::F32s(proto::F32Column::default()),
        DataType::F64 => Values::F64s(proto::F64Column::default()),
        DataType::Bool => Values::Bools(proto::BoolColumn::default()),
        DataType::Text => Values::Strings(proto::StringColumn::default()),
        DataType::Uuid | DataType::Blob => Values::Bytes(proto::BytesColumn::default()),
    }
}

/// Rows, pushed one at a time and stored by column.
pub(super) struct Batch {
    /// Each column's type, to start another batch like this one.
    types: Vec<DataType>,
    columns: Vec<proto::Column>,
    rows: usize,
    /// The estimated encoded size of its values, leaving out each column's framing.
    size: usize,
}

impl Batch {
    /// An empty batch of `columns`.
    pub fn new(columns: &[ResultColumn]) -> Self {
        Batch::of_types(columns.iter().map(|c| c.data_type).collect())
    }

    /// An empty batch of columns of `types`.
    fn of_types(types: Vec<DataType>) -> Self {
        let columns = types
            .iter()
            .map(|&column_type| proto::Column {
                values: Some(no_values(column_type)),
                null_rows: Vec::new(),
            })
            .collect();
        Batch { types, columns, rows: 0, size: 0 }
    }

    /// An empty batch of the same columns as this.
    pub fn like(&self) -> Self {
        Batch::of_types(self.types.clone())
    }

    pub fn len(&self) -> usize {
        self.rows
    }

    /// How many columns it has.
    pub fn width(&self) -> usize {
        self.columns.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    /// About the bytes it takes encoded.
    pub fn size(&self) -> usize {
        self.size
    }

    /// Adds a row: a value per column, of the column's type, or `None` for a `NULL`.
    ///
    /// # Panics
    /// If a value isn't of its column's type.
    pub fn push<'a>(&mut self, values: impl IntoIterator<Item = Option<ValueRef<'a>>>) {
        let row = u32::try_from(self.rows).expect("a batch has fewer than 2^32 rows");
        for (column, value) in self.columns.iter_mut().zip(values) {
            let proto::Column { values: Some(values), null_rows } = column else {
                unreachable!("every column has values");
            };
            let Some(value) = value else {
                null_rows.push(row);
                push_zero(values);
                // Its row in `null_rows`, and the zero in its place.
                self.size += encoded_len_varint(row.into()) + 8;
                continue;
            };
            self.size += push_value(values, value);
        }
        self.rows += 1;
    }

    /// Adds the `row`-th row of `other`, a batch of the same columns.
    pub fn push_row_of(&mut self, other: &Batch, row: usize) {
        self.push(other.row(row));
    }

    /// Adds the rows of `later`, a batch of the same columns.
    pub fn append(&mut self, later: Batch) {
        let before = u32::try_from(self.rows).expect("a batch has fewer than 2^32 rows");
        for (column, later) in self.columns.iter_mut().zip(later.columns) {
            column.null_rows.extend(later.null_rows.iter().map(|row| before + row));
            let values = column.values.as_mut().expect("every column has values");
            append_values(values, later.values.expect("every column has values"));
        }
        self.rows += later.rows;
        self.size += later.size;
    }

    /// Its first `rows` rows.
    pub fn first(self, rows: usize) -> Self {
        if self.rows <= rows {
            return self;
        }
        let mut first = self.like();
        for row in 0..rows {
            first.push_row_of(&self, row);
        }
        first
    }

    /// The values of the `row`-th row.
    pub fn row(&self, row: usize) -> impl Iterator<Item = Option<ValueRef<'_>>> {
        (0..self.columns.len()).map(move |column| self.value_at(column, row))
    }

    /// The value at `row` of `column`.
    #[allow(clippy::cast_possible_truncation)] // 8- and 16-bit integers fit what they came from.
    fn value_at(&self, column: usize, row: usize) -> Option<ValueRef<'_>> {
        let column_type = self.types[column];
        let column = &self.columns[column];
        let index = u32::try_from(row).expect("a batch has fewer than 2^32 rows");
        if column.null_rows.binary_search(&index).is_ok() {
            return None;
        }
        let values = column.values.as_ref().expect("every column has values");
        Some(match (column_type, values) {
            (DataType::I8, Values::I32s(c)) => ValueRef::I8(c.values[row] as i8),
            (DataType::I16, Values::I32s(c)) => ValueRef::I16(c.values[row] as i16),
            (DataType::I32, Values::I32s(c)) => ValueRef::I32(c.values[row]),
            (DataType::I64, Values::I64s(c)) => ValueRef::I64(c.values[row]),
            (DataType::U8, Values::U32s(c)) => ValueRef::U8(c.values[row] as u8),
            (DataType::U16, Values::U32s(c)) => ValueRef::U16(c.values[row] as u16),
            (DataType::U32, Values::U32s(c)) => ValueRef::U32(c.values[row]),
            (DataType::U64, Values::U64s(c)) => ValueRef::U64(c.values[row]),
            (DataType::F32, Values::F32s(c)) => ValueRef::F32(c.values[row]),
            (DataType::F64, Values::F64s(c)) => ValueRef::F64(c.values[row]),
            (DataType::Bool, Values::Bools(c)) => ValueRef::Bool(c.values[row]),
            (DataType::Time(unit), Values::U64s(c)) => ValueRef::Time { time: c.values[row], unit },
            (DataType::Duration, Values::I64s(c)) => ValueRef::Duration(c.values[row]),
            (DataType::Uuid, Values::Bytes(c)) => {
                let bytes = c.values[row].as_slice().try_into().expect("a UUID is 16 bytes");
                ValueRef::Uuid(u128::from_be_bytes(bytes))
            }
            (DataType::Text, Values::Strings(c)) => ValueRef::Text(&c.values[row]),
            (DataType::Blob, Values::Bytes(c)) => ValueRef::Blob(&c.values[row]),
            (other, _) => unreachable!("{other} values in another type's column"),
        })
    }

    /// The batch as it's sent.
    pub fn into_proto(self) -> proto::Batch {
        proto::Batch { columns: self.columns }
    }
}

/// Adds a value to `values` that stands in for a `NULL`: its type's zero.
fn push_zero(values: &mut Values) {
    match values {
        Values::F64s(c) => c.values.push(0.0),
        Values::F32s(c) => c.values.push(0.0),
        Values::I32s(c) => c.values.push(0),
        Values::U32s(c) => c.values.push(0),
        Values::I64s(c) => c.values.push(0),
        Values::U64s(c) => c.values.push(0),
        Values::Bools(c) => c.values.push(false),
        Values::Strings(c) => c.values.push(String::new()),
        Values::Bytes(c) => c.values.push(Vec::new()),
    }
}

/// Moves the values of `later` to the end of `values`, a column of the same type.
fn append_values(values: &mut Values, later: Values) {
    match (values, later) {
        (Values::F64s(c), Values::F64s(mut l)) => c.values.append(&mut l.values),
        (Values::F32s(c), Values::F32s(mut l)) => c.values.append(&mut l.values),
        (Values::I32s(c), Values::I32s(mut l)) => c.values.append(&mut l.values),
        (Values::U32s(c), Values::U32s(mut l)) => c.values.append(&mut l.values),
        (Values::I64s(c), Values::I64s(mut l)) => c.values.append(&mut l.values),
        (Values::U64s(c), Values::U64s(mut l)) => c.values.append(&mut l.values),
        (Values::Bools(c), Values::Bools(mut l)) => c.values.append(&mut l.values),
        (Values::Strings(c), Values::Strings(mut l)) => c.values.append(&mut l.values),
        (Values::Bytes(c), Values::Bytes(mut l)) => c.values.append(&mut l.values),
        _ => unreachable!("batches of the same columns"),
    }
}

/// Appends `value` to `values` (an 8- or 16-bit integer to a 32-bit column), and returns its
/// estimated encoded size.
///
/// # Panics
/// If `values` aren't of its type.
fn push_value(values: &mut Values, value: ValueRef) -> usize {
    match (values, value) {
        (Values::F64s(c), ValueRef::F64(v)) => {
            c.values.push(v);
            8
        }
        (Values::F32s(c), ValueRef::F32(v)) => {
            c.values.push(v);
            4
        }
        (Values::I32s(c), ValueRef::I8(v)) => push_i32(c, v.into()),
        (Values::I32s(c), ValueRef::I16(v)) => push_i32(c, v.into()),
        (Values::I32s(c), ValueRef::I32(v)) => push_i32(c, v),
        (Values::U32s(c), ValueRef::U8(v)) => push_u32(c, v.into()),
        (Values::U32s(c), ValueRef::U16(v)) => push_u32(c, v.into()),
        (Values::U32s(c), ValueRef::U32(v)) => push_u32(c, v),
        (Values::I64s(c), ValueRef::I64(v) | ValueRef::Duration(v)) => {
            c.values.push(v);
            encoded_len_varint(v.cast_unsigned())
        }
        (Values::U64s(c), ValueRef::U64(v) | ValueRef::Time { time: v, .. }) => {
            c.values.push(v);
            encoded_len_varint(v)
        }
        (Values::Bools(c), ValueRef::Bool(v)) => {
            c.values.push(v);
            1
        }
        (Values::Strings(c), ValueRef::Text(text)) => {
            c.values.push(text.to_string());
            1 + encoded_len_varint(text.len() as u64) + text.len()
        }
        (Values::Bytes(c), ValueRef::Uuid(uuid)) => {
            c.values.push(uuid.to_be_bytes().to_vec());
            2 + size_of::<u128>()
        }
        (Values::Bytes(c), ValueRef::Blob(blob)) => {
            c.values.push(blob.to_vec());
            1 + encoded_len_varint(blob.len() as u64) + blob.len()
        }
        (_, value) => panic!("{value:?} isn't of its column's type"),
    }
}

fn push_i32(c: &mut proto::I32Column, v: i32) -> usize {
    c.values.push(v);
    // Zigzag, as a `sint32` is encoded.
    encoded_len_varint(u64::from(((v << 1) ^ (v >> 31)).cast_unsigned()))
}

fn push_u32(c: &mut proto::U32Column, v: u32) -> usize {
    c.values.push(v);
    encoded_len_varint(v.into())
}

/// The number of values.
pub(super) fn values_len(values: &Values) -> usize {
    match values {
        Values::F64s(v) => v.values.len(),
        Values::F32s(v) => v.values.len(),
        Values::I32s(v) => v.values.len(),
        Values::U32s(v) => v.values.len(),
        Values::I64s(v) => v.values.len(),
        Values::U64s(v) => v.values.len(),
        Values::Bools(v) => v.values.len(),
        Values::Strings(v) => v.values.len(),
        Values::Bytes(v) => v.values.len(),
    }
}

/// The number of rows in `batch`.
pub(super) fn rows(batch: &proto::Batch) -> usize {
    batch.columns.first().and_then(|c| c.values.as_ref()).map_or(0, values_len)
}

/// Rows split into batches of about `max_bytes` bytes each, so a result is sent in pieces a client
/// can take.
pub(super) struct Batches {
    full: Vec<Batch>,
    last: Batch,
    max_bytes: usize,
}

impl Batches {
    /// Batches sized for streaming.
    pub fn streamed(columns: &[ResultColumn]) -> Self {
        Batches::with_limit(columns, MAX_BATCH_BYTES)
    }

    /// One batch with no limit (see `into_single`).
    pub fn unbounded(columns: &[ResultColumn]) -> Self {
        Batches::with_limit(columns, usize::MAX)
    }

    fn with_limit(columns: &[ResultColumn], max_bytes: usize) -> Self {
        Batches { full: Vec::new(), last: Batch::new(columns), max_bytes }
    }

    /// About the bytes they all take encoded.
    pub fn size(&self) -> usize {
        self.full.iter().chain([&self.last]).map(Batch::size).sum()
    }

    /// The batch to add a row to: a new one once the last is full.
    fn next(&mut self) -> &mut Batch {
        if self.last.size >= self.max_bytes {
            let next = self.last.like();
            self.full.push(std::mem::replace(&mut self.last, next));
        }
        &mut self.last
    }

    /// The full batches, in order, leaving the one being filled.
    pub fn take_full(&mut self) -> Vec<Batch> {
        std::mem::take(&mut self.full)
    }

    /// Adds the rows of `batch`.
    pub fn append(&mut self, batch: Batch) {
        if self.last.size.saturating_add(batch.size) <= self.max_bytes {
            self.last.append(batch);
        } else {
            self.full.push(std::mem::replace(&mut self.last, batch));
        }
    }

    /// The batches with rows so far, in order, leaving none.
    pub fn take(&mut self) -> Vec<Batch> {
        let next = self.last.like();
        let last = std::mem::replace(&mut self.last, next);
        let mut batches = self.take_full();
        batches.push(last);
        batches.retain(|batch| !batch.is_empty());
        batches
    }

    /// As `Batch::push`.
    pub fn push<'a>(&mut self, values: impl IntoIterator<Item = Option<ValueRef<'a>>>) {
        self.next().push(values);
    }

    /// As `Batch::push_row_of`.
    pub fn push_row_of(&mut self, other: &Batch, row: usize) {
        self.next().push_row_of(other, row);
    }

    /// The single batch of an `unbounded` `Batches`, possibly empty: a result always has one.
    pub fn into_single(self) -> Batch {
        debug_assert!(self.full.is_empty(), "unbounded batches never fill");
        self.last
    }
}

/// A whole result set of `rows`.
pub(super) fn row_set(columns: &[ResultColumn], rows: &[Row]) -> proto::RowSet {
    let mut batch = Batch::new(columns);
    for row in rows {
        batch.push(row.0.iter().map(|value| value.as_ref().map(Value::as_ref)));
    }
    proto::RowSet { schema: Some(schema(columns)), batch: Some(batch.into_proto()) }
}

/// A result set, sent as `StatementResult`s: the first has the schema, each has one batch, and the
/// last has the statistics (or a message of its own, if they don't fit). Each is held until the
/// next exists, so the last one is known.
pub struct ResultStream<'a> {
    tx: &'a mpsc::Sender<Result<StatementResult, ExecuteError>>,
    /// The schema, until a message takes it.
    schema: Option<proto::Schema>,
    /// The message with the latest batch, not yet sent.
    last: Option<StatementResult>,
    rows: u64,
}

impl<'a> ResultStream<'a> {
    /// A stream of a result set of `columns`, to `tx`, with nothing sent yet.
    pub fn new(
        tx: &'a mpsc::Sender<Result<StatementResult, ExecuteError>>,
        columns: &[ResultColumn],
    ) -> Self {
        ResultStream { tx, schema: Some(schema(columns)), last: None, rows: 0 }
    }

    /// How many rows it has had.
    pub fn rows(&self) -> u64 {
        self.rows
    }

    /// Sends `batch`. Returns `false` once the client has gone.
    pub(super) async fn push(&mut self, batch: Batch) -> bool {
        self.rows += batch.len() as u64;
        let next = self.message(batch.into_proto());
        match self.last.replace(next) {
            Some(full) => self.tx.send(Ok(full)).await.is_ok(),
            None => true,
        }
    }

    /// Ends the stream with `statistics`.
    pub async fn finish(mut self, statistics: Statistics) {
        // A result with no rows still has its schema, in a message of its own.
        let mut last = match self.last.take() {
            Some(last) => last,
            None => self.message(proto::Batch::default()),
        };
        last.statistics = Some(statistics);
        if last.encoded_len() > MAX_RESULT_BYTES {
            let statistics = last.statistics.take();
            if self.tx.send(Ok(last)).await.is_err() {
                return;
            }
            last = StatementResult { body: None, statistics };
        }
        // Sending fails only once the client has gone.
        let _ = self.tx.send(Ok(last)).await;
    }

    /// A message of `batch`'s rows, with the schema if no message had it.
    fn message(&mut self, batch: proto::Batch) -> StatementResult {
        let rows = proto::RowSet { schema: self.schema.take(), batch: Some(batch) };
        StatementResult { body: Some(Body::Rows(rows)), statistics: None }
    }
}
