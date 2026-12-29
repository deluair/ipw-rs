//! Zero-dependency streaming CSV reader/writer and JSON serializer/parser built on Rust `std`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Cursor, Read, Write};
use std::path::Path;

use crate::data::ObservationalData;
use crate::error::{IpwError, Result};
use crate::linalg::Matrix;

/// Fast streaming RFC-4180 CSV record reader over any [`BufRead`] byte stream.
///
/// Parses headers once on construction and streams rows one at a time in $O(\text{ncols})$
/// working memory while handling quoted fields, escaped `""`, embedded newlines, CRLF/LF,
/// and leading UTF-8 BOM.
pub struct StreamingCsvReader<R: BufRead> {
    reader: R,
    headers: Vec<String>,
    line_buf: String,
    line_num: usize,
    eof: bool,
}

impl<R: BufRead> StreamingCsvReader<R> {
    /// Initialize a streaming CSV reader and parse the header row.
    pub fn new(mut reader: R) -> Result<Self> {
        let mut line_buf = String::new();
        let mut line_num = 0usize;
        let mut eof = false;

        let header_record = loop {
            match read_next_csv_record(&mut reader, &mut line_buf, &mut line_num, &mut eof)? {
                Some((_, rec)) => {
                    if rec.len() == 1 && rec[0].trim().is_empty() {
                        continue;
                    }
                    break rec;
                }
                None => {
                    return Err(IpwError::EmptyInput {
                        context: "io::StreamingCsvReader::new".to_string(),
                    });
                }
            }
        };

        let headers: Vec<String> = header_record
            .into_iter()
            .enumerate()
            .map(|(idx, h)| {
                let stripped = if idx == 0 {
                    h.strip_prefix('\u{feff}').unwrap_or(&h)
                } else {
                    &h
                };
                stripped.trim().to_string()
            })
            .collect();

        if headers.is_empty() {
            return Err(IpwError::EmptyInput {
                context: "io::StreamingCsvReader header has 0 columns".to_string(),
            });
        }

        Ok(Self {
            reader,
            headers,
            line_buf,
            line_num,
            eof,
        })
    }

    /// Parsed header column names.
    pub fn headers(&self) -> &[String] {
        &self.headers
    }

    /// Read the next non-empty CSV record, validating column count against `headers`.
    ///
    /// Returns `Ok(Some((line_number, fields)))` or `Ok(None)` at EOF.
    pub fn next_record(&mut self) -> Result<Option<(usize, Vec<String>)>> {
        let ncols = self.headers.len();
        loop {
            match read_next_csv_record(
                &mut self.reader,
                &mut self.line_buf,
                &mut self.line_num,
                &mut self.eof,
            )? {
                Some((rec_line, rec)) => {
                    if rec.len() == 1 && rec[0].trim().is_empty() {
                        continue;
                    }
                    if rec.len() != ncols {
                        return Err(IpwError::CsvParseError {
                            line: rec_line,
                            detail: format!("expected {ncols} columns, got {}", rec.len()),
                        });
                    }
                    return Ok(Some((rec_line, rec)));
                }
                None => return Ok(None),
            }
        }
    }
}

impl StreamingCsvReader<BufReader<File>> {
    /// Open a CSV file on disk for buffered streaming.
    pub fn from_path(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        Self::new(BufReader::with_capacity(64 * 1024, file))
    }
}

fn read_next_csv_record<R: BufRead>(
    reader: &mut R,
    line_buf: &mut String,
    line_num: &mut usize,
    eof: &mut bool,
) -> Result<Option<(usize, Vec<String>)>> {
    if *eof {
        return Ok(None);
    }

    line_buf.clear();
    let n_read = reader.read_line(line_buf)?;
    if n_read == 0 {
        *eof = true;
        return Ok(None);
    }
    *line_num += 1;
    let start_line = *line_num;

    let mut fields: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut field_start = true;

    loop {
        let mut chars = line_buf.chars().peekable();
        while let Some(ch) = chars.next() {
            if in_quotes {
                match ch {
                    '"' => {
                        if chars.peek() == Some(&'"') {
                            chars.next();
                            field.push('"');
                        } else {
                            in_quotes = false;
                        }
                    }
                    '\r' => {
                        if chars.peek() == Some(&'\n') {
                            chars.next();
                            field.push('\n');
                        } else {
                            field.push('\r');
                        }
                    }
                    other => field.push(other),
                }
            } else {
                match ch {
                    '"' if field_start => {
                        in_quotes = true;
                        field_start = false;
                    }
                    ',' => {
                        fields.push(std::mem::take(&mut field));
                        field_start = true;
                    }
                    '\r' => {
                        if chars.peek() == Some(&'\n') {
                            chars.next();
                        }
                        fields.push(std::mem::take(&mut field));
                        return Ok(Some((start_line, fields)));
                    }
                    '\n' => {
                        fields.push(std::mem::take(&mut field));
                        return Ok(Some((start_line, fields)));
                    }
                    other => {
                        field.push(other);
                        field_start = false;
                    }
                }
            }
        }

        if !in_quotes {
            fields.push(field);
            return Ok(Some((start_line, fields)));
        }

        // Multi-line quoted field continues onto next physical line.
        line_buf.clear();
        let more = reader.read_line(line_buf)?;
        if more == 0 {
            *eof = true;
            return Err(IpwError::CsvParseError {
                line: start_line,
                detail: "unclosed quoted field at EOF".to_string(),
            });
        }
        *line_num += 1;
    }
}

/// Stream an [`ObservationalData`] dataset directly from a CSV file on disk without
/// materializing unselected columns in memory.
///
/// Uses a zero-allocation quote-free `&str` fast path for standard numeric rows while
/// falling back seamlessly to the full multi-line RFC-4180 parser for quoted rows.
pub fn stream_observational_csv(
    path: &Path,
    outcome_col: &str,
    treatment_col: &str,
    covariate_cols: &[String],
    weight_col: Option<&str>,
    drop_missing: bool,
) -> Result<ObservationalData> {
    if covariate_cols.is_empty() {
        return Err(IpwError::EmptyInput {
            context: "io::stream_observational_csv covariate_cols".to_string(),
        });
    }
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(256 * 1024, file);
    let mut line_buf = String::with_capacity(1024);
    let mut line_num = 0usize;
    let mut eof = false;

    let header_record = loop {
        match read_next_csv_record(&mut reader, &mut line_buf, &mut line_num, &mut eof)? {
            Some((_, rec)) => {
                if rec.len() == 1 && rec[0].trim().is_empty() {
                    continue;
                }
                break rec;
            }
            None => {
                return Err(IpwError::EmptyInput {
                    context: "io::stream_observational_csv".to_string(),
                });
            }
        }
    };

    let headers: Vec<String> = header_record
        .into_iter()
        .enumerate()
        .map(|(idx, h)| {
            let stripped = if idx == 0 {
                h.strip_prefix('\u{feff}').unwrap_or(&h)
            } else {
                &h
            };
            stripped.trim().to_string()
        })
        .collect();
    let ncols = headers.len();

    let find_col = |name: &str, param: &str| -> Result<usize> {
        headers
            .iter()
            .position(|h| h == name)
            .ok_or_else(|| IpwError::InvalidParameter {
                name: param.to_string(),
                detail: format!("column `{name}` not found in CSV headers"),
            })
    };

    let y_idx = find_col(outcome_col, "outcome_col")?;
    let d_idx = find_col(treatment_col, "treatment_col")?;
    let mut x_idxs = Vec::with_capacity(covariate_cols.len());
    for cname in covariate_cols {
        x_idxs.push(find_col(cname, "covariate_cols")?);
    }
    let w_idx = match weight_col {
        Some(wname) => Some(find_col(wname, "weight_col")?),
        None => None,
    };

    let p = x_idxs.len();
    let mut y = Vec::new();
    let mut d = Vec::new();
    let mut x_data = Vec::new();
    let mut weights = w_idx.map(|_| Vec::new());
    let mut row_buf = vec![0.0_f64; p];
    let mut field_ranges: Vec<(usize, usize)> = Vec::with_capacity(ncols);

    while !eof {
        line_buf.clear();
        let n_read = reader.read_line(&mut line_buf)?;
        if n_read == 0 {
            break;
        }
        line_num += 1;

        if !line_buf.as_bytes().contains(&b'"') {
            let trimmed_line = line_buf.trim_end_matches(&['\r', '\n'][..]);
            if trimmed_line.trim().is_empty() {
                continue;
            }
            field_ranges.clear();
            let bytes = trimmed_line.as_bytes();
            let mut start = 0usize;
            for (pos, &b) in bytes.iter().enumerate() {
                if b == b',' {
                    field_ranges.push((start, pos));
                    start = pos + 1;
                }
            }
            field_ranges.push((start, bytes.len()));
            if field_ranges.len() != ncols {
                return Err(IpwError::CsvParseError {
                    line: line_num,
                    detail: format!("expected {ncols} columns, got {}", field_ranges.len()),
                });
            }
            append_parsed_row_by_fn(
                line_num,
                |idx| {
                    let (s, e) = field_ranges[idx];
                    &trimmed_line[s..e]
                },
                y_idx,
                d_idx,
                &x_idxs,
                w_idx,
                outcome_col,
                treatment_col,
                covariate_cols,
                drop_missing,
                &mut row_buf,
                &mut y,
                &mut d,
                &mut x_data,
                &mut weights,
            )?;
        } else {
            let rec = parse_quoted_record_from_current_line(
                &mut reader,
                &mut line_buf,
                &mut line_num,
                &mut eof,
            )?;
            if rec.len() == 1 && rec[0].trim().is_empty() {
                continue;
            }
            if rec.len() != ncols {
                return Err(IpwError::CsvParseError {
                    line: line_num,
                    detail: format!("expected {ncols} columns, got {}", rec.len()),
                });
            }
            append_parsed_row_by_fn(
                line_num,
                |idx| rec[idx].as_str(),
                y_idx,
                d_idx,
                &x_idxs,
                w_idx,
                outcome_col,
                treatment_col,
                covariate_cols,
                drop_missing,
                &mut row_buf,
                &mut y,
                &mut d,
                &mut x_data,
                &mut weights,
            )?;
        }
    }

    let n_kept = y.len();
    let x_mat = Matrix::from_vec(n_kept, p, x_data)?;
    ObservationalData::new(y, d, x_mat, Some(covariate_cols.to_vec()), weights)
}

fn parse_quoted_record_from_current_line<R: BufRead>(
    reader: &mut R,
    line_buf: &mut String,
    line_num: &mut usize,
    eof: &mut bool,
) -> Result<Vec<String>> {
    let start_line = *line_num;
    let mut fields: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut field_start = true;

    loop {
        let mut chars = line_buf.chars().peekable();
        while let Some(ch) = chars.next() {
            if in_quotes {
                match ch {
                    '"' => {
                        if chars.peek() == Some(&'"') {
                            chars.next();
                            field.push('"');
                        } else {
                            in_quotes = false;
                        }
                    }
                    '\r' => {
                        if chars.peek() == Some(&'\n') {
                            chars.next();
                            field.push('\n');
                        } else {
                            field.push('\r');
                        }
                    }
                    other => field.push(other),
                }
            } else {
                match ch {
                    '"' if field_start => {
                        in_quotes = true;
                        field_start = false;
                    }
                    ',' => {
                        fields.push(std::mem::take(&mut field));
                        field_start = true;
                    }
                    '\r' => {
                        if chars.peek() == Some(&'\n') {
                            chars.next();
                        }
                        fields.push(std::mem::take(&mut field));
                        return Ok(fields);
                    }
                    '\n' => {
                        fields.push(std::mem::take(&mut field));
                        return Ok(fields);
                    }
                    other => {
                        field.push(other);
                        field_start = false;
                    }
                }
            }
        }

        if !in_quotes {
            fields.push(field);
            return Ok(fields);
        }

        line_buf.clear();
        let more = reader.read_line(line_buf)?;
        if more == 0 {
            *eof = true;
            return Err(IpwError::CsvParseError {
                line: start_line,
                detail: "unclosed quoted field at EOF".to_string(),
            });
        }
        *line_num += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn append_parsed_row_by_fn<'a, F>(
    line: usize,
    field_at: F,
    y_idx: usize,
    d_idx: usize,
    x_idxs: &[usize],
    w_idx: Option<usize>,
    outcome_col: &str,
    treatment_col: &str,
    covariate_cols: &[String],
    drop_missing: bool,
    row_buf: &mut [f64],
    y: &mut Vec<f64>,
    d: &mut Vec<u8>,
    x_data: &mut Vec<f64>,
    weights: &mut Option<Vec<f64>>,
) -> Result<()>
where
    F: Fn(usize) -> &'a str,
{
    let y_val = match parse_finite_f64(field_at(y_idx)) {
        Ok(v) => v,
        Err(msg) => {
            if drop_missing {
                return Ok(());
            }
            return Err(IpwError::CsvParseError {
                line,
                detail: format!("outcome column `{outcome_col}`: {msg}"),
            });
        }
    };
    let d_val = match parse_binary_treatment(field_at(d_idx)) {
        Ok(v) => v,
        Err(msg) => {
            if drop_missing {
                return Ok(());
            }
            return Err(IpwError::CsvParseError {
                line,
                detail: format!("treatment column `{treatment_col}`: {msg}"),
            });
        }
    };

    for (pos, &col_idx) in x_idxs.iter().enumerate() {
        match parse_finite_f64(field_at(col_idx)) {
            Ok(v) => row_buf[pos] = v,
            Err(msg) => {
                if drop_missing {
                    return Ok(());
                }
                return Err(IpwError::CsvParseError {
                    line,
                    detail: format!("covariate column `{}`: {msg}", covariate_cols[pos]),
                });
            }
        }
    }

    let w_val = if let Some(wi) = w_idx {
        match parse_finite_f64(field_at(wi)) {
            Ok(v) if v > 0.0 => Some(v),
            Ok(v) => {
                if drop_missing {
                    return Ok(());
                }
                return Err(IpwError::CsvParseError {
                    line,
                    detail: format!("base weight must be > 0, got {v}"),
                });
            }
            Err(msg) => {
                if drop_missing {
                    return Ok(());
                }
                return Err(IpwError::CsvParseError {
                    line,
                    detail: format!("weight column: {msg}"),
                });
            }
        }
    } else {
        None
    };

    y.push(y_val);
    d.push(d_val);
    x_data.extend_from_slice(row_buf);
    if let (Some(wv), Some(wvec)) = (w_val, weights.as_mut()) {
        wvec.push(wv);
    }
    Ok(())
}

/// In-memory tabular CSV representation with header names and string rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsvTable {
    /// Column headers from line 1.
    pub headers: Vec<String>,
    /// Data rows, each guaranteed to match `headers.len()`.
    pub rows: Vec<Vec<String>>,
}

impl CsvTable {
    /// Read and parse an RFC-4180 CSV file from disk via buffered streaming.
    pub fn from_path(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        Self::from_reader(BufReader::with_capacity(64 * 1024, file))
    }

    /// Read and parse an RFC-4180 CSV table from any [`Read`] stream.
    pub fn from_reader<R: Read>(reader: R) -> Result<Self> {
        let mut stream = StreamingCsvReader::new(BufReader::new(reader))?;
        let headers = stream.headers().to_vec();
        let mut rows = Vec::new();
        while let Some((_, row)) = stream.next_record()? {
            rows.push(row);
        }
        Ok(Self { headers, rows })
    }

    /// Parse an RFC-4180 CSV string.
    pub fn from_str_csv(content: &str) -> Result<Self> {
        let text = content.strip_prefix('\u{feff}').unwrap_or(content);
        if text.trim().is_empty() {
            return Err(IpwError::EmptyInput {
                context: "io::CsvTable::from_str_csv".to_string(),
            });
        }
        Self::from_reader(Cursor::new(text.as_bytes()))
    }

    /// Write this table to disk as RFC-4180 CSV.
    pub fn to_path(&self, path: &Path) -> Result<()> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        write_csv_row(&mut writer, &self.headers)?;
        for row in &self.rows {
            if row.len() != self.headers.len() {
                return Err(IpwError::DimensionMismatch {
                    expected: self.headers.len(),
                    actual: row.len(),
                    context: "io::CsvTable::to_path row width".to_string(),
                });
            }
            write_csv_row(&mut writer, row)?;
        }
        writer.flush()?;
        Ok(())
    }

    /// Look up a column index by header name.
    pub fn col_index(&self, name: &str) -> Option<usize> {
        self.headers.iter().position(|h| h == name)
    }

    /// Extract a named column as `Vec<f64>`, failing with [`IpwError::CsvParseError`] on missing/non-finite entries.
    pub fn col_f64(&self, name: &str) -> Result<Vec<f64>> {
        let idx = self
            .col_index(name)
            .ok_or_else(|| IpwError::InvalidParameter {
                name: "column".to_string(),
                detail: format!("column `{name}` not found in CSV headers"),
            })?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (r, row) in self.rows.iter().enumerate() {
            let v = parse_finite_f64(&row[idx]).map_err(|msg| IpwError::CsvParseError {
                line: r + 2,
                detail: format!("column `{name}`: {msg}"),
            })?;
            out.push(v);
        }
        Ok(out)
    }

    /// Extract a named column as `Vec<i64>`.
    pub fn col_i64(&self, name: &str) -> Result<Vec<i64>> {
        let idx = self
            .col_index(name)
            .ok_or_else(|| IpwError::InvalidParameter {
                name: "column".to_string(),
                detail: format!("column `{name}` not found in CSV headers"),
            })?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (r, row) in self.rows.iter().enumerate() {
            let raw = row[idx].trim();
            let v = raw.parse::<i64>().map_err(|_| IpwError::CsvParseError {
                line: r + 2,
                detail: format!("column `{name}`: cannot parse `{raw}` as i64"),
            })?;
            out.push(v);
        }
        Ok(out)
    }

    /// Extract a named column as trimmed string slices `Vec<&str>`.
    pub fn col_str(&self, name: &str) -> Result<Vec<&str>> {
        let idx = self
            .col_index(name)
            .ok_or_else(|| IpwError::InvalidParameter {
                name: "column".to_string(),
                detail: format!("column `{name}` not found in CSV headers"),
            })?;
        Ok(self.rows.iter().map(|row| row[idx].trim()).collect())
    }

    /// Extract a validated [`ObservationalData`] dataset from named columns.
    ///
    /// Rows containing empty or non-numeric cells in the selected columns can either
    /// error (`drop_missing = false`) or be filtered out (`drop_missing = true`).
    pub fn to_observational_data(
        &self,
        outcome_col: &str,
        treatment_col: &str,
        covariate_cols: &[String],
        weight_col: Option<&str>,
        drop_missing: bool,
    ) -> Result<ObservationalData> {
        if covariate_cols.is_empty() {
            return Err(IpwError::EmptyInput {
                context: "io::CsvTable::to_observational_data covariate_cols".to_string(),
            });
        }
        let y_idx = self
            .col_index(outcome_col)
            .ok_or_else(|| IpwError::InvalidParameter {
                name: "outcome_col".to_string(),
                detail: format!("column `{outcome_col}` not found in CSV headers"),
            })?;
        let d_idx = self
            .col_index(treatment_col)
            .ok_or_else(|| IpwError::InvalidParameter {
                name: "treatment_col".to_string(),
                detail: format!("column `{treatment_col}` not found in CSV headers"),
            })?;
        let mut x_idxs = Vec::with_capacity(covariate_cols.len());
        for cname in covariate_cols {
            let idx = self
                .col_index(cname)
                .ok_or_else(|| IpwError::InvalidParameter {
                    name: "covariate_cols".to_string(),
                    detail: format!("column `{cname}` not found in CSV headers"),
                })?;
            x_idxs.push(idx);
        }
        let w_idx = match weight_col {
            Some(wname) => {
                Some(
                    self.col_index(wname)
                        .ok_or_else(|| IpwError::InvalidParameter {
                            name: "weight_col".to_string(),
                            detail: format!("column `{wname}` not found in CSV headers"),
                        })?,
                )
            }
            None => None,
        };

        let p = x_idxs.len();
        let mut y = Vec::with_capacity(self.rows.len());
        let mut d = Vec::with_capacity(self.rows.len());
        let mut x_data = Vec::with_capacity(self.rows.len() * p);
        let mut weights = w_idx.map(|_| Vec::with_capacity(self.rows.len()));
        let mut row_buf = vec![0.0_f64; p];

        for (r_idx, row) in self.rows.iter().enumerate() {
            let line = r_idx + 2;
            let y_val = match parse_finite_f64(&row[y_idx]) {
                Ok(v) => v,
                Err(msg) => {
                    if drop_missing {
                        continue;
                    }
                    return Err(IpwError::CsvParseError {
                        line,
                        detail: format!("outcome column `{outcome_col}`: {msg}"),
                    });
                }
            };
            let d_val = match parse_binary_treatment(&row[d_idx]) {
                Ok(v) => v,
                Err(msg) => {
                    if drop_missing {
                        continue;
                    }
                    return Err(IpwError::CsvParseError {
                        line,
                        detail: format!("treatment column `{treatment_col}`: {msg}"),
                    });
                }
            };

            let mut row_ok = true;
            for (pos, &col_idx) in x_idxs.iter().enumerate() {
                match parse_finite_f64(&row[col_idx]) {
                    Ok(v) => row_buf[pos] = v,
                    Err(msg) => {
                        if drop_missing {
                            row_ok = false;
                            break;
                        }
                        return Err(IpwError::CsvParseError {
                            line,
                            detail: format!("covariate column `{}`: {msg}", covariate_cols[pos]),
                        });
                    }
                }
            }
            if !row_ok {
                continue;
            }

            let w_val = if let Some(wi) = w_idx {
                match parse_finite_f64(&row[wi]) {
                    Ok(v) if v > 0.0 => Some(v),
                    Ok(v) => {
                        if drop_missing {
                            continue;
                        }
                        return Err(IpwError::CsvParseError {
                            line,
                            detail: format!("base weight must be > 0, got {v}"),
                        });
                    }
                    Err(msg) => {
                        if drop_missing {
                            continue;
                        }
                        return Err(IpwError::CsvParseError {
                            line,
                            detail: format!("weight column: {msg}"),
                        });
                    }
                }
            } else {
                None
            };

            y.push(y_val);
            d.push(d_val);
            x_data.extend_from_slice(&row_buf);
            if let (Some(wv), Some(wvec)) = (w_val, weights.as_mut()) {
                wvec.push(wv);
            }
        }

        let n_kept = y.len();
        let x_mat = Matrix::from_vec(n_kept, p, x_data)?;
        ObservationalData::new(y, d, x_mat, Some(covariate_cols.to_vec()), weights)
    }
}

fn parse_finite_f64(raw: &str) -> std::result::Result<f64, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("na")
        || trimmed.eq_ignore_ascii_case("nan")
        || trimmed.eq_ignore_ascii_case("null")
    {
        return Err("missing value".to_string());
    }
    let val = trimmed
        .parse::<f64>()
        .map_err(|_| format!("cannot parse `{trimmed}` as f64"))?;
    if !val.is_finite() {
        return Err(format!("non-finite float `{trimmed}`"));
    }
    Ok(val)
}

fn parse_binary_treatment(raw: &str) -> std::result::Result<u8, String> {
    let trimmed = raw.trim();
    match trimmed {
        "0" | "0.0" | "false" | "FALSE" => Ok(0),
        "1" | "1.0" | "true" | "TRUE" => Ok(1),
        _ => {
            let v = parse_finite_f64(trimmed)?;
            if v == 0.0 {
                Ok(0)
            } else if v == 1.0 {
                Ok(1)
            } else {
                Err(format!("expected binary 0/1, got `{trimmed}`"))
            }
        }
    }
}

fn write_csv_row<W: Write>(writer: &mut W, fields: &[String]) -> Result<()> {
    for (i, field) in fields.iter().enumerate() {
        if i > 0 {
            writer.write_all(b",")?;
        }
        let needs_quote = field.contains(',')
            || field.contains('"')
            || field.contains('\n')
            || field.contains('\r');
        if needs_quote {
            writer.write_all(b"\"")?;
            for ch in field.chars() {
                if ch == '"' {
                    writer.write_all(b"\"\"")?;
                } else {
                    let mut buf = [0u8; 4];
                    let s = ch.encode_utf8(&mut buf);
                    writer.write_all(s.as_bytes())?;
                }
            }
            writer.write_all(b"\"")?;
        } else {
            writer.write_all(field.as_bytes())?;
        }
    }
    writer.write_all(b"\n")?;
    Ok(())
}

/// Minimal zero-dependency JSON AST for structured CLI and benchmark reporting.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON IEEE-754 floating-point number (non-finite values serialize as `null`).
    Number(f64),
    /// JSON integer.
    Integer(i64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// JSON object with deterministic lexicographically sorted keys.
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Render as compact single-line JSON.
    pub fn to_json_string(&self) -> String {
        let mut buf = String::new();
        self.write_compact(&mut buf);
        buf
    }

    /// Render as pretty-printed indented JSON.
    pub fn to_json_pretty(&self) -> String {
        let mut buf = String::new();
        self.write_pretty(&mut buf, 0);
        buf
    }

    /// Parse a UTF-8 JSON document into a [`JsonValue`] (zero external crates).
    pub fn from_str_json(input: &str) -> Result<Self> {
        let bytes = input.as_bytes();
        let mut pos = 0usize;
        skip_json_ws(bytes, &mut pos);
        if pos >= bytes.len() {
            return Err(IpwError::EmptyInput {
                context: "io::JsonValue::from_str_json".to_string(),
            });
        }
        let val = parse_json_value(bytes, &mut pos)?;
        skip_json_ws(bytes, &mut pos);
        if pos != bytes.len() {
            return Err(IpwError::IoError {
                message: format!("trailing characters in JSON at byte {pos}"),
            });
        }
        Ok(val)
    }

    fn write_escaped_str(s: &str, out: &mut String) {
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    out.push_str(&format!("\\u{:04x}", c as u32));
                }
                c => out.push(c),
            }
        }
        out.push('"');
    }

    fn write_compact(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Integer(n) => out.push_str(&n.to_string()),
            Self::Number(x) => {
                if x.is_finite() {
                    out.push_str(&format!("{x}"));
                } else {
                    out.push_str("null");
                }
            }
            Self::String(s) => Self::write_escaped_str(s, out),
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
            Self::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    Self::write_escaped_str(k, out);
                    out.push(':');
                    v.write_compact(out);
                }
                out.push('}');
            }
        }
    }

    fn write_pretty(&self, out: &mut String, indent: usize) {
        match self {
            Self::Array(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push_str("[\n");
                let child = indent + 2;
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(",\n");
                    }
                    for _ in 0..child {
                        out.push(' ');
                    }
                    item.write_pretty(out, child);
                }
                out.push('\n');
                for _ in 0..indent {
                    out.push(' ');
                }
                out.push(']');
            }
            Self::Object(map) => {
                if map.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push_str("{\n");
                let child = indent + 2;
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push_str(",\n");
                    }
                    for _ in 0..child {
                        out.push(' ');
                    }
                    Self::write_escaped_str(k, out);
                    out.push_str(": ");
                    v.write_pretty(out, child);
                }
                out.push('\n');
                for _ in 0..indent {
                    out.push(' ');
                }
                out.push('}');
            }
            _ => self.write_compact(out),
        }
    }
}

fn skip_json_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && matches!(bytes[*pos], b' ' | b'\t' | b'\n' | b'\r') {
        *pos += 1;
    }
}

fn parse_json_value(bytes: &[u8], pos: &mut usize) -> Result<JsonValue> {
    skip_json_ws(bytes, pos);
    if *pos >= bytes.len() {
        return Err(IpwError::IoError {
            message: "unexpected EOF while parsing JSON".to_string(),
        });
    }
    match bytes[*pos] {
        b'n' => {
            if bytes.get(*pos..*pos + 4) == Some(b"null") {
                *pos += 4;
                Ok(JsonValue::Null)
            } else {
                Err(IpwError::IoError {
                    message: format!("invalid JSON literal at byte {}", *pos),
                })
            }
        }
        b't' => {
            if bytes.get(*pos..*pos + 4) == Some(b"true") {
                *pos += 4;
                Ok(JsonValue::Bool(true))
            } else {
                Err(IpwError::IoError {
                    message: format!("invalid JSON literal at byte {}", *pos),
                })
            }
        }
        b'f' => {
            if bytes.get(*pos..*pos + 5) == Some(b"false") {
                *pos += 5;
                Ok(JsonValue::Bool(false))
            } else {
                Err(IpwError::IoError {
                    message: format!("invalid JSON literal at byte {}", *pos),
                })
            }
        }
        b'"' => Ok(JsonValue::String(parse_json_string(bytes, pos)?)),
        b'[' => {
            *pos += 1;
            skip_json_ws(bytes, pos);
            let mut arr = Vec::new();
            if bytes.get(*pos) == Some(&b']') {
                *pos += 1;
                return Ok(JsonValue::Array(arr));
            }
            loop {
                arr.push(parse_json_value(bytes, pos)?);
                skip_json_ws(bytes, pos);
                match bytes.get(*pos) {
                    Some(b',') => *pos += 1,
                    Some(b']') => {
                        *pos += 1;
                        break;
                    }
                    _ => {
                        return Err(IpwError::IoError {
                            message: format!("expected `,` or `]` in JSON array at byte {}", *pos),
                        });
                    }
                }
            }
            Ok(JsonValue::Array(arr))
        }
        b'{' => {
            *pos += 1;
            skip_json_ws(bytes, pos);
            let mut map = BTreeMap::new();
            if bytes.get(*pos) == Some(&b'}') {
                *pos += 1;
                return Ok(JsonValue::Object(map));
            }
            loop {
                skip_json_ws(bytes, pos);
                let key = parse_json_string(bytes, pos)?;
                skip_json_ws(bytes, pos);
                if bytes.get(*pos) != Some(&b':') {
                    return Err(IpwError::IoError {
                        message: format!("expected `:` after JSON key at byte {}", *pos),
                    });
                }
                *pos += 1;
                let val = parse_json_value(bytes, pos)?;
                map.insert(key, val);
                skip_json_ws(bytes, pos);
                match bytes.get(*pos) {
                    Some(b',') => *pos += 1,
                    Some(b'}') => {
                        *pos += 1;
                        break;
                    }
                    _ => {
                        return Err(IpwError::IoError {
                            message: format!(
                                "expected `,` or `}}` in JSON object at byte {}",
                                *pos
                            ),
                        });
                    }
                }
            }
            Ok(JsonValue::Object(map))
        }
        b'-' | b'0'..=b'9' => parse_json_number(bytes, pos),
        other => Err(IpwError::IoError {
            message: format!("unexpected byte `{}` in JSON at {}", other as char, *pos),
        }),
    }
}

fn parse_json_string(bytes: &[u8], pos: &mut usize) -> Result<String> {
    if bytes.get(*pos) != Some(&b'"') {
        return Err(IpwError::IoError {
            message: format!("expected `\"` at byte {}", *pos),
        });
    }
    *pos += 1;
    let mut out = String::new();
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b == b'"' {
            *pos += 1;
            return Ok(out);
        }
        if b == b'\\' {
            *pos += 1;
            let esc = *bytes.get(*pos).ok_or_else(|| IpwError::IoError {
                message: "unterminated escape in JSON string".to_string(),
            })?;
            *pos += 1;
            match esc {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\u{0008}'),
                b'f' => out.push('\u{000c}'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    let hex_slice = bytes.get(*pos..*pos + 4).ok_or_else(|| IpwError::IoError {
                        message: "incomplete \\uXXXX escape in JSON string".to_string(),
                    })?;
                    let hex_str =
                        std::str::from_utf8(hex_slice).map_err(|_| IpwError::IoError {
                            message: "non-ASCII \\uXXXX escape in JSON".to_string(),
                        })?;
                    let code = u32::from_str_radix(hex_str, 16).map_err(|_| IpwError::IoError {
                        message: format!("invalid hex `{hex_str}` in JSON string"),
                    })?;
                    let ch = char::from_u32(code).ok_or_else(|| IpwError::IoError {
                        message: format!("invalid Unicode scalar U+{code:04x} in JSON"),
                    })?;
                    out.push(ch);
                    *pos += 4;
                }
                other => {
                    return Err(IpwError::IoError {
                        message: format!("unknown JSON escape `\\{}`", other as char),
                    });
                }
            }
        } else {
            let rest = std::str::from_utf8(&bytes[*pos..]).map_err(|_| IpwError::IoError {
                message: "invalid UTF-8 in JSON string".to_string(),
            })?;
            let ch = rest.chars().next().ok_or_else(|| IpwError::IoError {
                message: "unexpected EOF in JSON string".to_string(),
            })?;
            out.push(ch);
            *pos += ch.len_utf8();
        }
    }
    Err(IpwError::IoError {
        message: "unterminated JSON string".to_string(),
    })
}

fn parse_json_number(bytes: &[u8], pos: &mut usize) -> Result<JsonValue> {
    let start = *pos;
    let mut is_float = false;
    while *pos < bytes.len() {
        match bytes[*pos] {
            b'-' | b'+' | b'0'..=b'9' => *pos += 1,
            b'.' | b'e' | b'E' => {
                is_float = true;
                *pos += 1;
            }
            _ => break,
        }
    }
    let token = std::str::from_utf8(&bytes[start..*pos]).map_err(|_| IpwError::IoError {
        message: "invalid UTF-8 in JSON number".to_string(),
    })?;
    if !is_float {
        if let Ok(iv) = token.parse::<i64>() {
            return Ok(JsonValue::Integer(iv));
        }
    }
    let fv = token.parse::<f64>().map_err(|_| IpwError::IoError {
        message: format!("invalid JSON number `{token}`"),
    })?;
    Ok(JsonValue::Number(fv))
}
