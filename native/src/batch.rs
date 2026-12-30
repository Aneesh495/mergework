use crate::{wire, Error, Id, Result, Tokenizer, MAX_INPUT};

/// Each record is independently segmented. An empty record still occupies a slot.
pub const MAX_RECORDS: usize = 8192;
pub const MAX_BATCH_BYTES: usize = 524_288;

impl Tokenizer {
    pub fn encode_batch(&self, records: &[Vec<u8>]) -> Result<Vec<Vec<Id>>> {
        if records.len() > MAX_RECORDS {
            return Err(Error::Budget);
        }
        let mut bytes = 0;
        for raw in records {
            if raw.len() > MAX_INPUT || raw.len() > MAX_BATCH_BYTES - bytes {
                return Err(Error::Budget);
            }
            bytes += raw.len();
        }
        records.iter().map(|record| self.encode(record)).collect()
    }

    pub fn encode_hex_batch(&self, records: &[String]) -> Result<Vec<Vec<Id>>> {
        if records.len() > MAX_RECORDS {
            return Err(Error::Budget);
        }
        let mut size = 0;
        let mut binary = Vec::with_capacity(records.len());
        for record in records {
            if record.len() > 2 * MAX_INPUT || record.len() > 2 * MAX_BATCH_BYTES - size {
                return Err(Error::Budget);
            }
            size += record.len();
            binary.push(wire::unhex(record)?);
        }
        self.encode_batch(&binary)
    }
}
