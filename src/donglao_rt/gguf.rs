//! Reader for the GGUF files of the student model (`cpp/tools/convert_gguf.py`), memory-mapped.
use crate::donglao_rt::simd::f16_to_f32;
use crate::donglao_rt::{Error, Result};
use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;

#[derive(Clone, Debug)]
pub enum Value {
    U32(u32),
    F32(f32),
    Strings(Vec<String>),
    /// A type the runtime does not use.
    Other,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    F32,
    F16,
    I32,
    /// Rows of blocks of 32 values: a half-float scale and 32 signed bytes.
    Q8,
}

struct Info {
    /// ggml order: the innermost dimension first.
    dims: Vec<usize>,
    kind: Kind,
    bytes: Range<usize>,
}

enum Backing {
    Mmap(memmap2::Mmap),
    Static(&'static [u8]),
}

impl std::ops::Deref for Backing {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Backing::Mmap(m) => m,
            Backing::Static(s) => s,
        }
    }
}

pub struct Gguf {
    map: Backing,
    pub meta: HashMap<String, Value>,
    tensors: HashMap<String, Info>,
}

struct Cursor<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .at
            .checked_add(n)
            .filter(|&e| e <= self.data.len())
            .ok_or_else(|| Error::new("GGUF file is truncated"))?;
        let s = &self.data[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn len(&mut self) -> Result<usize> {
        usize::try_from(self.u64()?).map_err(|_| Error::new("GGUF length does not fit in memory"))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.len()?;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| Error::new("GGUF string is not UTF-8"))
    }
    fn value(&mut self, ty: u32) -> Result<Value> {
        const SIZES: [usize; 13] = [1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8];
        Ok(match ty {
            4 => Value::U32(self.u32()?),
            6 => Value::F32(f32::from_bits(self.u32()?)),
            8 => {
                self.string()?;
                Value::Other
            }
            9 => {
                let (item, n) = (self.u32()?, self.len()?);
                if item == 8 {
                    let mut v = Vec::new();
                    for _ in 0..n {
                        v.push(self.string()?);
                    }
                    Value::Strings(v)
                } else {
                    let size = SIZES.get(item as usize).copied().filter(|&s| s > 0);
                    let size = size.ok_or_else(|| Error::new("GGUF: nested arrays are not supported"))?;
                    self.take(n.checked_mul(size).ok_or_else(|| Error::new("GGUF array is too long"))?)?;
                    Value::Other
                }
            }
            _ => {
                let size = SIZES
                    .get(ty as usize)
                    .ok_or_else(|| Error::new(format!("GGUF: unknown value type {ty}")))?;
                self.take(*size)?;
                Value::Other
            }
        })
    }
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Gguf> {
        let context = |e: std::io::Error| Error::new(format!("cannot read {}: {e}", path.display()));
        let file = std::fs::File::open(path).map_err(context)?;
        // SAFETY: the file is read-only here. Like every memory-mapped model, it must not be truncated while in use.
        let map = unsafe { memmap2::Mmap::map(&file) }.map_err(context)?;
        Self::parse(Backing::Mmap(map), &path.display().to_string())
    }

    /// Parse a GGUF file embedded directly in static memory (`.rodata`), avoiding extra copies.
    pub fn from_static(bytes: &'static [u8], label: &str) -> Result<Gguf> {
        Self::parse(Backing::Static(bytes), label)
    }

    fn parse(map: Backing, label: &str) -> Result<Gguf> {
        let mut c = Cursor { data: &map, at: 0 };
        if c.take(4)? != b"GGUF" || !(2..=3).contains(&c.u32()?) {
            return Err(Error::new(format!("{label} is not a GGUF v2/v3 file")));
        }
        let (n_tensors, n_meta) = (c.len()?, c.len()?);
        let mut meta = HashMap::new();
        for _ in 0..n_meta {
            let key = c.string()?;
            let ty = c.u32()?;
            meta.insert(key, c.value(ty)?);
        }
        let mut infos = Vec::new();
        for _ in 0..n_tensors {
            let name = c.string()?;
            let n_dims = c.u32()?;
            if n_dims > 4 {
                return Err(Error::new(format!("tensor {name} has {n_dims} dimensions")));
            }
            let mut dims = Vec::new();
            for _ in 0..n_dims {
                dims.push(c.len()?);
            }
            infos.push((name, dims, c.u32()?, c.len()?));
        }
        let align = match meta.get("general.alignment") {
            Some(&Value::U32(a)) if a.is_power_of_two() => a as usize,
            _ => 32,
        };
        let data = c.at.next_multiple_of(align);
        let mut tensors = HashMap::new();
        for (name, dims, ty, offset) in infos {
            let bad = || Error::new(format!("tensor {name} is damaged or has an unsupported type ({ty})"));
            let n = dims.iter().try_fold(1usize, |a, &b| a.checked_mul(b)).ok_or_else(bad)?;
            let (kind, size) = match ty {
                0 => (Kind::F32, n.checked_mul(4)),
                1 => (Kind::F16, n.checked_mul(2)),
                26 => (Kind::I32, n.checked_mul(4)),
                8 if dims.first().is_some_and(|d| d % 32 == 0) => (Kind::Q8, (n / 32).checked_mul(34)),
                _ => return Err(bad()),
            };
            let start = data.checked_add(offset).ok_or_else(bad)?;
            let end = size
                .and_then(|s| start.checked_add(s))
                .filter(|&e| e <= map.len())
                .ok_or_else(bad)?;
            tensors.insert(
                name,
                Info {
                    dims,
                    kind,
                    bytes: start..end,
                },
            );
        }
        Ok(Gguf { map, meta, tensors })
    }

    fn info(&self, name: &str) -> Result<&Info> {
        self.tensors
            .get(name)
            .ok_or_else(|| Error::new(format!("the model has no tensor {name}")))
    }

    /// `(rows, cols, kind, bytes)` of a matrix stored row by row.
    pub fn matrix(&self, name: &str) -> Result<(usize, usize, Kind, &[u8])> {
        let t = self.info(name)?;
        match t.dims[..] {
            [cols, rows] => Ok((rows, cols, t.kind, &self.map[t.bytes.clone()])),
            _ => Err(Error::new(format!("tensor {name} is not a matrix"))),
        }
    }

    /// All values as f32; fails unless there are exactly `len`.
    pub fn values(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        let t = self.info(name)?;
        let n: usize = t.dims.iter().product();
        if n != len {
            return Err(Error::new(format!("tensor {name} has {n} values, expected {len}")));
        }
        let b = &self.map[t.bytes.clone()];
        Ok(match t.kind {
            Kind::F32 => b.chunks_exact(4).map(|v| f32::from_le_bytes(v.try_into().unwrap())).collect(),
            Kind::F16 => b.chunks_exact(2).map(half).collect(),
            Kind::I32 => b
                .chunks_exact(4)
                .map(|v| i32::from_le_bytes(v.try_into().unwrap()) as f32)
                .collect(),
            Kind::Q8 => b
                .chunks_exact(34)
                .flat_map(|v| v[2..].iter().map(|&q| q as i8 as f32 * half(&v[..2])))
                .collect(),
        })
    }

    pub fn u32(&self, key: &str) -> Result<usize> {
        match self.meta.get(key) {
            Some(&Value::U32(v)) => Ok(v as usize),
            _ => Err(Error::new(format!("the model has no metadata {key}"))),
        }
    }

    pub fn f32(&self, key: &str) -> Result<f32> {
        match self.meta.get(key) {
            Some(&Value::F32(v)) => Ok(v),
            _ => Err(Error::new(format!("the model has no metadata {key}"))),
        }
    }
}

pub(crate) fn half(b: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[0], b[1]]))
}
