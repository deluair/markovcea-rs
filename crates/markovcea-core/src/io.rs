//! Zero-dependency streaming CSV reader, tabular CSV writer, and JSON serializer
//! written exclusively in Rust `std`.

use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::error::{MarkovceaError, Result};

/// Streaming RFC 4180 CSV reader over any [`BufRead`] source.
///
/// Reads one line at a time without loading the full file into memory, supporting
/// quoted fields, escaped quotes, and UTF-8 BOM stripping on the header line.
pub struct CsvReader<R: BufRead> {
    reader: R,
    headers: Vec<String>,
    buf: String,
    row_number: usize,
}

impl<R: BufRead> CsvReader<R> {
    /// Creates a streaming CSV reader and parses the header line.
    pub fn from_reader(mut reader: R) -> Result<Self> {
        let mut buf = String::new();
        loop {
            buf.clear();
            let bytes = reader
                .read_line(&mut buf)
                .map_err(|e| MarkovceaError::IoError {
                    context: String::from("CsvReader::from_reader"),
                    detail: e.to_string(),
                })?;
            if bytes == 0 {
                return Err(MarkovceaError::EmptyInput {
                    context: String::from("CsvReader::from_reader"),
                });
            }
            let trimmed = buf.trim_end_matches(['\r', '\n']);
            if !trimmed.trim().is_empty() {
                let clean = trimmed.strip_prefix('\u{feff}').unwrap_or(trimmed);
                let headers = split_csv_line(clean)?;
                if headers.is_empty() {
                    return Err(MarkovceaError::EmptyInput {
                        context: String::from("CsvReader headers"),
                    });
                }
                return Ok(Self {
                    reader,
                    headers,
                    buf: String::new(),
                    row_number: 0,
                });
            }
        }
    }

    /// Returns the parsed column header names.
    pub fn headers(&self) -> &[String] {
        &self.headers
    }

    /// Finds the zero-based column index matching `name`.
    pub fn column_index(&self, name: &str) -> Result<usize> {
        self.headers
            .iter()
            .position(|h| h == name)
            .ok_or_else(|| MarkovceaError::ParseError {
                context: String::from("CsvReader::column_index"),
                detail: format!("column '{name}' not found"),
            })
    }

    /// Reads and parses the next non-empty CSV data row, returning `Ok(None)` at EOF.
    pub fn next_row(&mut self) -> Result<Option<Vec<String>>> {
        loop {
            self.buf.clear();
            let bytes =
                self.reader
                    .read_line(&mut self.buf)
                    .map_err(|e| MarkovceaError::IoError {
                        context: format!("CsvReader row {}", self.row_number + 1),
                        detail: e.to_string(),
                    })?;
            if bytes == 0 {
                return Ok(None);
            }
            let trimmed = self.buf.trim_end_matches(['\r', '\n']);
            if trimmed.trim().is_empty() {
                continue;
            }
            self.row_number += 1;
            let fields = split_csv_line(trimmed)?;
            if fields.len() != self.headers.len() {
                return Err(MarkovceaError::ParseError {
                    context: format!("CsvReader row {}", self.row_number),
                    detail: format!(
                        "expected {} columns, found {}",
                        self.headers.len(),
                        fields.len()
                    ),
                });
            }
            return Ok(Some(fields));
        }
    }

    /// Collects all remaining rows into an in-memory [`CsvTable`].
    pub fn into_table(mut self) -> Result<CsvTable> {
        let mut rows = Vec::new();
        while let Some(row) = self.next_row()? {
            rows.push(row);
        }
        Ok(CsvTable {
            headers: self.headers,
            rows,
        })
    }
}

impl CsvReader<BufReader<File>> {
    /// Opens a file on disk as a buffered streaming [`CsvReader`].
    pub fn from_file(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|e| MarkovceaError::IoError {
            context: path.display().to_string(),
            detail: e.to_string(),
        })?;
        Self::from_reader(BufReader::new(file))
    }
}

/// In-memory tabular CSV representation with header row and string cells.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsvTable {
    /// Column header names.
    pub headers: Vec<String>,
    /// Data rows (each row has `headers.len()` fields when well-formed).
    pub rows: Vec<Vec<String>>,
}

impl CsvTable {
    /// Parses a CSV document from an in-memory string (RFC 4180 quoted fields supported).
    pub fn parse_csv(input: &str) -> Result<Self> {
        let mut lines = input.lines().filter(|line| !line.trim().is_empty());
        let raw_header = lines.next().ok_or_else(|| MarkovceaError::EmptyInput {
            context: String::from("CsvTable::parse_csv"),
        })?;
        let header_line = raw_header.strip_prefix('\u{feff}').unwrap_or(raw_header);
        let headers = split_csv_line(header_line)?;
        if headers.is_empty() {
            return Err(MarkovceaError::EmptyInput {
                context: String::from("CsvTable::parse_csv headers"),
            });
        }
        let mut rows = Vec::new();
        for (row_idx, line) in lines.enumerate() {
            let fields = split_csv_line(line)?;
            if fields.len() != headers.len() {
                return Err(MarkovceaError::ParseError {
                    context: format!("CsvTable row {}", row_idx + 1),
                    detail: format!("expected {} columns, found {}", headers.len(), fields.len()),
                });
            }
            rows.push(fields);
        }
        Ok(Self { headers, rows })
    }

    /// Reads and parses a CSV file from disk via buffered streaming.
    pub fn from_file(path: &Path) -> Result<Self> {
        CsvReader::from_file(path)?.into_table()
    }

    /// Finds the zero-based column index matching `name`.
    pub fn column_index(&self, name: &str) -> Result<usize> {
        self.headers
            .iter()
            .position(|h| h == name)
            .ok_or_else(|| MarkovceaError::ParseError {
                context: String::from("CsvTable::column_index"),
                detail: format!("column '{name}' not found"),
            })
    }

    /// Extracts and parses a numeric `f64` column by header name.
    pub fn column_f64(&self, name: &str) -> Result<Vec<f64>> {
        let idx = self.column_index(name)?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (row_idx, row) in self.rows.iter().enumerate() {
            let raw = row[idx].trim();
            let val: f64 = raw.parse().map_err(|_| MarkovceaError::ParseError {
                context: format!("CsvTable column '{name}' row {row_idx}"),
                detail: format!("cannot parse '{raw}' as f64"),
            })?;
            if !val.is_finite() {
                return Err(MarkovceaError::NonFiniteValue {
                    context: format!("CsvTable column '{name}' row {row_idx}"),
                    value: val,
                });
            }
            out.push(val);
        }
        Ok(out)
    }

    /// Extracts and parses a nullable numeric `f64` column (empty / `"NA"` / `"null"` cells become `None`).
    pub fn column_f64_opt(&self, name: &str) -> Result<Vec<Option<f64>>> {
        let idx = self.column_index(name)?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (row_idx, row) in self.rows.iter().enumerate() {
            let raw = row[idx].trim();
            if raw.is_empty() || raw.eq_ignore_ascii_case("NA") || raw.eq_ignore_ascii_case("null")
            {
                out.push(None);
                continue;
            }
            let val: f64 = raw.parse().map_err(|_| MarkovceaError::ParseError {
                context: format!("CsvTable column '{name}' row {row_idx}"),
                detail: format!("cannot parse '{raw}' as f64"),
            })?;
            if !val.is_finite() {
                return Err(MarkovceaError::NonFiniteValue {
                    context: format!("CsvTable column '{name}' row {row_idx}"),
                    value: val,
                });
            }
            out.push(Some(val));
        }
        Ok(out)
    }

    /// Extracts and parses an integer `i64` column by header name.
    pub fn column_i64(&self, name: &str) -> Result<Vec<i64>> {
        let idx = self.column_index(name)?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (row_idx, row) in self.rows.iter().enumerate() {
            let raw = row[idx].trim();
            let val: i64 = raw.parse().map_err(|_| MarkovceaError::ParseError {
                context: format!("CsvTable column '{name}' row {row_idx}"),
                detail: format!("cannot parse '{raw}' as i64"),
            })?;
            out.push(val);
        }
        Ok(out)
    }

    /// Extracts string references for column `name`.
    pub fn column_str(&self, name: &str) -> Result<Vec<&str>> {
        let idx = self.column_index(name)?;
        Ok(self.rows.iter().map(|row| row[idx].as_str()).collect())
    }

    /// Serializes the table to an RFC 4180 CSV string.
    pub fn to_csv_string(&self) -> String {
        let mut out = String::new();
        write_csv_row(&mut out, &self.headers);
        for row in &self.rows {
            write_csv_row(&mut out, row);
        }
        out
    }

    /// Writes the CSV table to disk.
    pub fn write_file(&self, path: &Path) -> Result<()> {
        fs::write(path, self.to_csv_string()).map_err(|e| MarkovceaError::IoError {
            context: path.display().to_string(),
            detail: e.to_string(),
        })
    }
}

fn split_csv_line(line: &str) -> Result<Vec<String>> {
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut chars = line.chars().peekable();
    let mut in_quotes = false;

    while let Some(ch) = chars.next() {
        match ch {
            '"' if in_quotes => {
                if chars.peek() == Some(&'"') {
                    let _ = chars.next();
                    current.push('"');
                } else {
                    in_quotes = false;
                }
            }
            '"' if !in_quotes && current.is_empty() => {
                in_quotes = true;
            }
            ',' if !in_quotes => {
                fields.push(std::mem::take(&mut current));
            }
            '\r' if !in_quotes => {}
            other => current.push(other),
        }
    }
    if in_quotes {
        return Err(MarkovceaError::ParseError {
            context: String::from("split_csv_line"),
            detail: String::from("unterminated quoted CSV field"),
        });
    }
    fields.push(current);
    Ok(fields)
}

fn write_csv_row(out: &mut String, fields: &[String]) {
    for (i, field) in fields.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        if field.contains(',')
            || field.contains('"')
            || field.contains('\n')
            || field.contains('\r')
        {
            out.push('"');
            for ch in field.chars() {
                if ch == '"' {
                    out.push('"');
                }
                out.push(ch);
            }
            out.push('"');
        } else {
            out.push_str(field);
        }
    }
    out.push('\n');
}

/// Minimal zero-dependency JSON value tree for deterministic CLI and benchmark reporting.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON finite IEEE-754 number (non-finite numbers serialize as `null`).
    Number(f64),
    /// JSON UTF-8 string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// Order-preserving JSON object of `(key, value)` entries.
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Convenience constructor building a [`JsonValue::Array`] from an `f64` slice.
    pub fn from_f64_slice(values: &[f64]) -> Self {
        Self::Array(values.iter().map(|&v| Self::Number(v)).collect())
    }

    /// Serializes this value into compact JSON text.
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_compact(&mut out);
        out
    }

    /// Serializes this value into human-readable pretty-printed JSON text.
    pub fn to_json_pretty(&self) -> String {
        let mut out = String::new();
        self.write_pretty(&mut out, 0);
        out.push('\n');
        out
    }

    /// Writes pretty-printed JSON to disk.
    pub fn write_file(&self, path: &Path) -> Result<()> {
        fs::write(path, self.to_json_pretty()).map_err(|e| MarkovceaError::IoError {
            context: path.display().to_string(),
            detail: e.to_string(),
        })
    }

    fn write_compact(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Number(x) => {
                if x.is_finite() {
                    let clean = if *x == 0.0 { 0.0 } else { *x };
                    out.push_str(&format!("{clean}"));
                } else {
                    out.push_str("null");
                }
            }
            Self::String(s) => write_json_escaped(out, s),
            Self::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_compact(out);
                }
                out.push(']');
            }
            Self::Object(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_json_escaped(out, k);
                    out.push(':');
                    v.write_compact(out);
                }
                out.push('}');
            }
        }
    }

    fn write_pretty(&self, out: &mut String, indent: usize) {
        match self {
            Self::Null | Self::Bool(_) | Self::Number(_) | Self::String(_) => {
                self.write_compact(out);
            }
            Self::Array(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push_str("[\n");
                for (i, item) in items.iter().enumerate() {
                    push_indent(out, indent + 2);
                    item.write_pretty(out, indent + 2);
                    if i + 1 < items.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                push_indent(out, indent);
                out.push(']');
            }
            Self::Object(entries) => {
                if entries.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push_str("{\n");
                for (i, (k, v)) in entries.iter().enumerate() {
                    push_indent(out, indent + 2);
                    write_json_escaped(out, k);
                    out.push_str(": ");
                    v.write_pretty(out, indent + 2);
                    if i + 1 < entries.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                push_indent(out, indent);
                out.push('}');
            }
        }
    }
}

fn push_indent(out: &mut String, spaces: usize) {
    for _ in 0..spaces {
        out.push(' ');
    }
}

fn write_json_escaped(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}
