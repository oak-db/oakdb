//! The engine's gRPC API, generated from `proto/engine/v1/engine.proto`, and how its types map to
//! the language's.

pub mod engine {
    #[allow(clippy::pedantic, clippy::excessive_nesting)]
    pub mod v1 {
        tonic::include_proto!("engine.v1");
    }
}

use engine::v1 as proto;
use language::types::{DataType, TimeUnit};

impl proto::ColumnSchema {
    /// The column `name`, of `data_type`.
    #[must_use]
    pub fn of(name: &str, data_type: DataType) -> Self {
        let column_type = match data_type {
            DataType::I8 => proto::ColumnType::I8,
            DataType::I16 => proto::ColumnType::I16,
            DataType::I32 => proto::ColumnType::I32,
            DataType::I64 => proto::ColumnType::I64,
            DataType::U8 => proto::ColumnType::U8,
            DataType::U16 => proto::ColumnType::U16,
            DataType::U32 => proto::ColumnType::U32,
            DataType::U64 => proto::ColumnType::U64,
            DataType::F32 => proto::ColumnType::F32,
            DataType::F64 => proto::ColumnType::F64,
            DataType::Bool => proto::ColumnType::Bool,
            DataType::Time(_) => proto::ColumnType::Time,
            DataType::Text => proto::ColumnType::Text,
            DataType::Blob => proto::ColumnType::Blob,
            DataType::Uuid => proto::ColumnType::Uuid,
            DataType::Duration => proto::ColumnType::Duration,
        };
        proto::ColumnSchema {
            name: name.to_string(),
            r#type: column_type.into(),
            time_unit: match data_type {
                DataType::Time(unit) => Some(proto::TimeUnit::from(unit).into()),
                _ => None,
            },
        }
    }

    /// Its type; `None` if unspecified or invalid.
    #[must_use]
    pub fn data_type(&self) -> Option<DataType> {
        Some(match self.r#type() {
            proto::ColumnType::I8 => DataType::I8,
            proto::ColumnType::I16 => DataType::I16,
            proto::ColumnType::I32 => DataType::I32,
            proto::ColumnType::I64 => DataType::I64,
            proto::ColumnType::U8 => DataType::U8,
            proto::ColumnType::U16 => DataType::U16,
            proto::ColumnType::U32 => DataType::U32,
            proto::ColumnType::U64 => DataType::U64,
            proto::ColumnType::F32 => DataType::F32,
            proto::ColumnType::F64 => DataType::F64,
            proto::ColumnType::Bool => DataType::Bool,
            proto::ColumnType::Text => DataType::Text,
            proto::ColumnType::Blob => DataType::Blob,
            proto::ColumnType::Uuid => DataType::Uuid,
            proto::ColumnType::Duration => DataType::Duration,
            proto::ColumnType::Time => DataType::Time(TimeUnit::try_from(self.time_unit()).ok()?),
            proto::ColumnType::Unspecified => return None,
        })
    }
}

impl From<TimeUnit> for proto::TimeUnit {
    fn from(unit: TimeUnit) -> Self {
        match unit {
            TimeUnit::Days => proto::TimeUnit::Days,
            TimeUnit::Hours => proto::TimeUnit::Hours,
            TimeUnit::Minutes => proto::TimeUnit::Minutes,
            TimeUnit::Seconds => proto::TimeUnit::Seconds,
            TimeUnit::Milliseconds => proto::TimeUnit::Milliseconds,
            TimeUnit::Microseconds => proto::TimeUnit::Microseconds,
            TimeUnit::Nanoseconds => proto::TimeUnit::Nanoseconds,
        }
    }
}

/// Fails for `Unspecified`.
impl TryFrom<proto::TimeUnit> for TimeUnit {
    type Error = ();

    fn try_from(unit: proto::TimeUnit) -> Result<Self, ()> {
        Ok(match unit {
            proto::TimeUnit::Days => TimeUnit::Days,
            proto::TimeUnit::Hours => TimeUnit::Hours,
            proto::TimeUnit::Minutes => TimeUnit::Minutes,
            proto::TimeUnit::Seconds => TimeUnit::Seconds,
            proto::TimeUnit::Milliseconds => TimeUnit::Milliseconds,
            proto::TimeUnit::Microseconds => TimeUnit::Microseconds,
            proto::TimeUnit::Nanoseconds => TimeUnit::Nanoseconds,
            proto::TimeUnit::Unspecified => return Err(()),
        })
    }
}
