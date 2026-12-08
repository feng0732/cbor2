use crate::types::{
    CBOREncodeError, CBOREncodeValueError, CBORSimpleValue, CBORTag, UndefinedType,
};
use crate::utils::PyImportable;
use bigdecimal::BigDecimal;
use bigdecimal::num_bigint::BigInt;
use half::f16;
use pyo3::exceptions::{PyLookupError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{
    PyBool, PyByteArray, PyBytes, PyCFunction, PyComplex, PyDict, PyFloat, PyFrozenSet, PyInt,
    PyList, PyMapping, PyNone, PySequence, PySet, PyString, PyTuple, PyType,
};
use pyo3::{IntoPyObjectExt, Py, PyAny, intern, pyclass};
use std::collections::HashMap;
use std::mem::{swap, take};

type EncoderFn = fn(&Bound<CBOREncoder>, &Bound<PyAny>) -> PyResult<()>;
type EncoderLookupVec = Vec<(Py<PyType>, EncoderFn)>;

static DATETIME_COMBINE_FUNC: PyImportable = PyImportable::new("datetime", "datetime.combine");
static TZINFO_TYPE: PyImportable = PyImportable::new("datetime", "tzinfo");
static ZERO_TIME: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static STDLIB_ENCODERS: PyOnceLock<EncoderLookupVec> = PyOnceLock::new();

/// A map entry (or set element) paired with the CBOR encoding of its key.
///
/// Canonical CBOR sorts keys by the length of their encoded representation first, and then by
/// the encoded bytes themselves, which is the same ordering Python's tuple comparison gives for
/// the ``(length, bytes)`` pairs previously produced via ``sorted(..., key=...)``.
///
/// All encoded keys live in a single shared buffer (``SortEntries::encoded``) referenced by
/// offsets, so encoding a large collection needs just one big allocation instead of one small
/// allocation per key.
struct SortEntry<'py> {
    key: Bound<'py, PyAny>,
    value: Option<Bound<'py, PyAny>>,
    /// Half-open range of the key's encoding inside ``SortEntries::encoded``
    encoded_range: std::ops::Range<usize>,
    /// Whether the key was produced by the shallow scalar encoder and therefore matches the
    /// bytes the regular encoder would emit for the key
    shallow: bool,
    /// Position of the entry before sorting, used as a tiebreaker so the ordering of keys with
    /// identical encodings matches Python's stable ``sorted()``
    index: usize,
}

/// The sorted entries of a canonical map or set together with the flat buffer holding the
/// encoded sort keys.
struct SortEntries<'py> {
    entries: Vec<SortEntry<'py>>,
    encoded: Vec<u8>,
}

impl<'py> SortEntries<'py> {
    fn encoded_of(&self, entry: &SortEntry<'_>) -> &[u8] {
        &self.encoded[entry.encoded_range.clone()]
    }
}

/// Wrap the given encoder function to gracefully handle cyclic data
/// structures.
///
/// If value sharing is enabled, this marks the given value shared in the
/// datastream on the first call. If the value has already been passed to this
/// method, a reference marker is instead written to the data stream and the
/// wrapped function is not called.
///
/// If value sharing is disabled, only infinite recursion protection is done.
#[pyfunction]
#[pyo3(signature = (wraps, /))]
pub fn shareable_encoder<'py>(
    py: Python<'py>,
    wraps: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyCFunction>> {
    // `wraps` is the original Python function
    let wraps = wraps.clone().unbind();
    PyCFunction::new_closure(
        py,
        None, // no module
        None, // no qualified name override
        move |args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>| -> PyResult<()> {
            let py = args.py();
            let encoder = args.get_item(0)?.cast_into::<CBOREncoder>()?;
            let value = args.get_item(1)?;
            CBOREncoder::encode_shared(&encoder, &value, || {
                wraps.call1(py, (&encoder, &value)).map(|_| ())
            })
        },
    )
}

/// The CBOREncoder class implements a fully featured CBOR encoder with several extensions for
/// handling shared references, big integers, rational numbers, and so on. Typically, the class is
/// not used directly, but the dump() and dumps() functions are called to indirectly construct and
/// use the class.
///
/// When the class is constructed manually, the main entry points are :meth:`encode` and
/// :meth:`encode_to_bytes`.
///
/// :param fp:
///     the file to write to (any file-like object opened for writing in binary mode)
/// :param datetime_as_timestamp:
///     set to :data:`True` to serialize datetimes as UNIX timestamps (this makes datetimes
///     more concise on the wire, but loses the timezone information)
/// :param timezone:
///     the default timezone to use for serializing naive datetimes; if this is not
///     specified naive datetimes will throw a :exc:`ValueError` when encoding is
///     attempted
/// :param value_sharing:
///     set to :data:`True` to allow more efficient serializing of repeated values
///     and, more importantly, cyclic data structures, at the cost of extra
///     line overhead
/// :param encoders:
///     An optional mapping for overriding the encoding for select Python types.
///     Each key in this mapping should be a Python type object, and the value a callable
///     that takes two arguments: the encoder object and the object to encode.
/// :param default:
///     a callable that is called by the encoder with two arguments (the encoder
///     instance and the value being encoded) when no suitable encoder has been found,
///     and should use the methods on the encoder to encode any objects it wants to add
///     to the data stream
/// :param canonical:
///     when :data:`True`, use "canonical" CBOR representation; this typically involves
///     sorting maps, sets, etc. into a pre-determined order ensuring that
///     serializations are comparable without decoding
/// :param date_as_datetime:
///     set to :data:`True` to serialize date objects as datetimes (CBOR tag 0), which was
///     the default behavior in previous releases (cbor2 <= 4.1.2).
/// :param string_referencing:
///     set to :data:`True` to allow more efficient serializing of repeated string values
/// :param indefinite_containers:
///     encode containers as indefinite (use stop code instead of specifying length)
#[pyclass(module = "cbor2")]
pub struct CBOREncoder {
    fp: Option<Py<PyAny>>,

    #[pyo3(get)]
    datetime_as_timestamp: bool,

    timezone: Option<Py<PyAny>>,

    #[pyo3(get)]
    value_sharing: bool,

    default: Option<Py<PyAny>>,

    #[pyo3(get)]
    canonical: bool,

    #[pyo3(get)]
    date_as_datetime: bool,

    #[pyo3(get)]
    string_referencing: bool,

    #[pyo3(get)]
    string_namespacing: bool,

    #[pyo3(get)]
    indefinite_containers: bool,

    encoders: Option<Py<PyMapping>>,
    write_method: Option<Py<PyAny>>,
    pub buffer: Vec<u8>,
    shared_containers: HashMap<usize, (Py<PyAny>, Option<Py<PyInt>>)>,
    string_references: HashMap<String, usize>,
    bytes_references: HashMap<Vec<u8>, usize>,
    encode_depth: usize,
}

const MAX_BUFFER_SIZE: usize = 4096;

/// Maximum allowed nesting depth of semantic tags in the encoder, mirroring the default
/// ``max_depth`` of the decoder. This prevents a stack overflow (and an interpreter crash)
/// when encoding self-referential tags constructed by the decoder via tags 28 and 29.
const MAX_ENCODE_DEPTH: usize = 400;

impl CBOREncoder {
    pub fn new_internal(
        fp: Option<&Bound<'_, PyAny>>,
        datetime_as_timestamp: bool,
        timezone: Option<&Bound<'_, PyAny>>,
        value_sharing: bool,
        encoders: Option<&Bound<'_, PyMapping>>,
        default: Option<&Bound<'_, PyAny>>,
        canonical: bool,
        date_as_datetime: bool,
        string_referencing: bool,
        indefinite_containers: bool,
    ) -> PyResult<Self> {
        let mut instance = Self {
            fp: None,
            datetime_as_timestamp,
            timezone: None,
            value_sharing,
            default: None,
            canonical,
            date_as_datetime,
            string_referencing,
            string_namespacing: string_referencing,
            indefinite_containers,
            encoders: encoders.map(|e| e.clone().unbind()),
            write_method: None,
            buffer: Vec::new(),
            shared_containers: HashMap::new(),
            string_references: HashMap::new(),
            bytes_references: HashMap::new(),
            encode_depth: 0,
        };
        if let Some(fp) = fp {
            instance.set_fp(fp)?;
        }
        instance.set_timezone(timezone)?;
        instance.set_default(default)?;
        Ok(instance)
    }

    fn encode_shared(
        slf: &Bound<'_, Self>,
        obj: &Bound<'_, PyAny>,
        f: impl FnOnce() -> PyResult<()>,
    ) -> PyResult<()> {
        let py = slf.py();
        let value_sharing = slf.borrow().value_sharing;
        let value_id = obj.as_ptr() as usize;

        let mut this = slf.borrow_mut();
        let option = this.shared_containers.get(&value_id);
        match option {
            None => {
                if value_sharing {
                    // Mark the container as shareable
                    let next_index = PyInt::new(py, this.shared_containers.len()).unbind();
                    this.shared_containers.insert(
                        value_id,
                        (obj.clone().unbind(), Some(next_index.clone_ref(py))),
                    );
                    this.encode_length(py, 6, Some(28))?;
                    drop(this);
                    f().map(|_| ())
                } else {
                    this.shared_containers
                        .insert(value_id, (obj.clone().unbind(), None));
                    drop(this);
                    let result = f();
                    slf.borrow_mut().shared_containers.remove(&value_id);
                    result.map(|_| ())
                }
            }
            Some((_, None)) => Err(CBOREncodeValueError::new_err(
                "cyclic data structure detected",
            )),
            Some((_, Some(index))) => {
                // Generate a reference to the previous index instead of
                // encoding this again
                let value = index.clone_ref(py);
                this.encode_length(py, 6, Some(29))?;
                drop(this);
                Self::encode_int(slf, value.bind(py))
            }
        }
    }

    /// Call the given function with value sharing disabled in the encoder.
    fn disable_value_sharing<T>(slf: &Bound<'_, Self>, f: impl FnOnce() -> T) -> T {
        let mut this = slf.borrow_mut();
        let old_value_sharing = this.value_sharing;
        this.value_sharing = false;
        drop(this);
        let result = f();
        slf.borrow_mut().value_sharing = old_value_sharing;
        result
    }

    /// Call the given function with string namespacing disabled in the encoder.
    fn disable_string_namespacing<T>(slf: &Bound<'_, Self>, f: impl FnOnce() -> T) -> T {
        let mut this = slf.borrow_mut();
        let old_string_namespacing = this.string_namespacing;
        this.string_namespacing = false;
        drop(this);
        let result = f();
        slf.borrow_mut().string_namespacing = old_string_namespacing;
        result
    }

    /// Call the given function with string referencing disabled in the encoder.
    fn disable_string_referencing<T>(slf: &Bound<'_, Self>, f: impl FnOnce() -> T) -> T {
        let mut this = slf.borrow_mut();
        let old_string_referencing = this.string_referencing;
        this.string_referencing = false;
        drop(this);
        let result = f();
        slf.borrow_mut().string_referencing = old_string_referencing;
        result
    }

    fn encode_container(
        slf: &Bound<'_, Self>,
        obj: &Bound<'_, PyAny>,
        f: impl FnOnce() -> PyResult<()>,
    ) -> PyResult<()> {
        if slf.borrow().string_namespacing {
            // Create a new string reference domain
            slf.borrow_mut().encode_length(slf.py(), 6, Some(256))?;
        }

        Self::disable_string_namespacing(slf, || Self::encode_shared(slf, obj, f))
    }

    fn write_internal(&mut self, py: Python<'_>, data: &[u8]) -> PyResult<()> {
        if data.len() > MAX_BUFFER_SIZE {
            self.flush(py)?;
        }
        self.buffer.extend_from_slice(data);
        self.maybe_flush(py)
    }

    fn write_byte(&mut self, py: Python<'_>, data: u8) -> PyResult<()> {
        self.buffer.push(data);
        self.maybe_flush(py)
    }

    fn flush(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Some(write_method) = &self.write_method {
            write_method.call1(py, (&*self.buffer,))?;
            self.buffer.clear();
        }
        Ok(())
    }

    fn maybe_flush(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.encode_depth == 0 || (self.fp.is_some() && self.buffer.len() >= MAX_BUFFER_SIZE) {
            self.flush(py)
        } else {
            Ok(())
        }
    }

    fn maybe_stringref(slf: &Bound<'_, Self>, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        let py = slf.py();
        let mut this = slf.borrow_mut();
        let (index, is_string, length) = if let Ok(py_string) = value.cast::<PyString>() {
            let string: String = py_string.extract()?;
            (
                this.string_references.get(&string).copied(),
                true,
                string.len(),
            )
        } else {
            let bytes: Vec<u8> = value.cast::<PyBytes>()?.extract()?;
            (
                this.bytes_references.get(&bytes).copied(),
                false,
                bytes.len(),
            )
        };
        match index {
            Some(index) => {
                drop(this);
                Self::encode_semantic(slf, 25, PyInt::new(py, index).as_any())?;
                Ok(true)
            }
            None => {
                let next_index = this.string_references.len() + this.bytes_references.len();
                let is_referenced = match next_index {
                    ..24 => length >= 3,
                    24..256 => length >= 4,
                    256..65536 => length >= 5,
                    65536..=4294967295 => length >= 7,
                    _ => length >= 11,
                };

                if is_referenced {
                    if is_string {
                        this.string_references.insert(value.extract()?, next_index);
                    } else {
                        this.bytes_references.insert(value.extract()?, next_index);
                    }
                }

                Ok(false)
            }
        }
    }

    /// Write a CBOR head (major tag + length argument) directly into ``out`` without touching
    /// the encoder's output buffer or flushing logic.
    fn write_length_into(out: &mut Vec<u8>, major_tag: u8, length: u64) {
        let major_tag = major_tag << 5;
        match length {
            ..24 => out.push(major_tag | length as u8),
            24..256 => {
                out.push(major_tag | 24);
                out.extend_from_slice(&(length as u8).to_be_bytes());
            }
            256..65536 => {
                out.push(major_tag | 25);
                out.extend_from_slice(&(length as u16).to_be_bytes());
            }
            65536..=4294967295 => {
                out.push(major_tag | 26);
                out.extend_from_slice(&(length as u32).to_be_bytes());
            }
            _ => {
                out.push(major_tag | 27);
                out.extend_from_slice(&length.to_be_bytes());
            }
        }
    }

    /// Encode the most common key types (strings, bytes, ints, floats, bools, None,
    /// bytearrays) directly into ``out``.
    ///
    /// The encodings of these scalar types do not depend on value sharing, string referencing
    /// or any other encoder state, so they can be serialized for the canonical sort key without
    /// the full recursive machinery. Returns ``false`` for anything that requires the full
    /// encoder (containers, semantic tags, custom encoders, ...).
    fn encode_shallow_key(
        out: &mut Vec<u8>,
        canonical: bool,
        key: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        // Ordered by expected frequency in map keys / set elements: strings first, then
        // integers (booleans must be checked before integers because bool is a subclass of
        // int), followed by the other scalar types
        if let Ok(string) = key.cast::<PyString>() {
            let encoded = string.to_str()?.as_bytes();
            let len = encoded.len() as u64;
            if len < 24 {
                out.push(0x60 | len as u8);
            } else {
                Self::write_length_into(out, 3, len);
            }
            out.extend_from_slice(encoded);
        } else if key.is_exact_instance_of::<PyBool>() {
            out.push(if key.extract::<bool>()? { 0xf5 } else { 0xf4 });
        } else if let Ok(int) = key.cast::<PyInt>() {
            if let Ok(value) = int.extract::<u64>() {
                Self::write_length_into(out, 0, value);
            } else if let Ok(value) = int.extract::<i64>() {
                // Negative integers within 64-bit range; encodes -value - 1
                Self::write_length_into(out, 1, (!value) as u64);
            } else {
                return Ok(false);
            }
        } else if let Ok(bytes) = key.cast::<PyBytes>() {
            let encoded = bytes.as_bytes();
            let len = encoded.len() as u64;
            if len < 24 {
                out.push(0x40 | len as u8);
            } else {
                Self::write_length_into(out, 2, len);
            }
            out.extend_from_slice(encoded);
        } else if key.is_none() {
            out.push(0xf6);
        } else if let Ok(byte_array) = key.cast::<PyByteArray>() {
            let encoded = byte_array.to_vec();
            Self::write_length_into(out, 2, encoded.len() as u64);
            out.extend_from_slice(&encoded);
        } else if let Ok(float) = key.cast::<PyFloat>() {
            let value = float.extract::<f64>()?;
            if value.is_nan() {
                out.extend_from_slice(&[0xf9, 0x7e, 0x00]);
            } else if value.is_infinite() {
                out.extend_from_slice(if value.is_sign_positive() {
                    &[0xf9, 0x7c, 0x00]
                } else {
                    &[0xf9, 0xfc, 0x00]
                });
            } else if canonical {
                // Find the shortest form that does not lose precision with the cast
                let value_32 = value as f32;
                if value_32 as f64 == value {
                    let value_16 = f16::from_f32(value_32);
                    if value_16.to_f32() == value_32 {
                        out.push(0xf9);
                        out.extend_from_slice(&value_16.to_be_bytes());
                    } else {
                        out.push(0xfa);
                        out.extend_from_slice(&value_32.to_be_bytes());
                    }
                } else {
                    out.push(0xfb);
                    out.extend_from_slice(&value.to_be_bytes());
                }
            } else {
                out.push(0xfb);
                out.extend_from_slice(&value.to_be_bytes());
            }
        } else {
            return Ok(false);
        }

        Ok(true)
    }

    /// Encode ``key`` for use as a canonical sort key, appending the result to ``out``.
    ///
    /// Scalar keys are encoded directly without touching the encoder's output buffer or any of
    /// its state. Other keys fall back to a full, state-isolated encoding run that mirrors the
    /// previous ``encode_sortable_key``: value sharing is disabled so the throwaway encoding
    /// does not register keys as shared values, while string referencing and namespacing stay
    /// enabled. ``encode_to_bytes`` opens a new string namespace (tag 256) for the key, which is
    /// part of its sort key and must be preserved when string referencing is active.
    ///
    /// Returns whether the shallow scalar encoder was used, in which case the appended bytes are
    /// exactly what the regular encoder would emit for the key.
    fn append_sort_key(
        slf: &Bound<'_, Self>,
        out: &mut Vec<u8>,
        key: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let canonical = slf.borrow().canonical;
        if Self::encode_shallow_key(out, canonical, key)? {
            return Ok(true);
        }

        let encoded = Self::disable_value_sharing(slf, || Self::encode_to_bytes(slf, key))?;
        out.extend_from_slice(&encoded);
        Ok(false)
    }

    /// Collect the items of a map (or the elements of a set), encode each key for canonical
    /// sorting and sort the resulting entries natively in Rust.
    ///
    /// The ordering mirrors Python's ``sorted(items, key=encode_sortable_item)``: keys are
    /// ordered by the length of their CBOR encoding first, and lexicographically by the encoded
    /// bytes when the lengths are equal. The sort is stable, so keys with identical encodings
    /// keep their original iteration order, matching the behavior of Python's Timsort.
    fn collect_sorted_entries<'py, I>(
        slf: &Bound<'py, Self>,
        items: I,
    ) -> PyResult<SortEntries<'py>>
    where
        I: IntoIterator<Item = PyResult<(Bound<'py, PyAny>, Option<Bound<'py, PyAny>>)>>,
    {
        let mut iterator = items.into_iter();
        let size_hint = iterator.size_hint().0;
        let mut entries: Vec<SortEntry<'py>> = Vec::with_capacity(size_hint);
        // Scalar keys are typically a handful of bytes, so this covers most collections without
        // ever reallocating the shared encoding buffer
        let mut encoded: Vec<u8> = Vec::with_capacity(size_hint * 16);

        for item in iterator.by_ref().enumerate() {
            let (index, item) = item;
            let (key, value) = item?;
            let start = encoded.len();
            let shallow = Self::append_sort_key(slf, &mut encoded, &key)?;
            entries.push(SortEntry {
                key,
                value,
                encoded_range: start..encoded.len(),
                shallow,
                index,
            });
        }

        // The original index is the final tiebreaker, which gives this unstable sort the same
        // result as Python's stable sorted() even when distinct keys share an encoding
        entries.sort_unstable_by(|a, b| {
            let a_bytes = &encoded[a.encoded_range.clone()];
            let b_bytes = &encoded[b.encoded_range.clone()];
            a_bytes
                .len()
                .cmp(&b_bytes.len())
                .then_with(|| a_bytes.cmp(b_bytes))
                .then_with(|| a.index.cmp(&b.index))
        });
        Ok(SortEntries { entries, encoded })
    }

    /// Write the key of a sorted canonical entry to the output stream, reusing the encoding
    /// already computed for sorting whenever it is guaranteed to be identical.
    ///
    /// Reuse is only safe for shallow scalar keys without custom encoders and without string
    /// referencing: a custom encoder could emit anything, and string referencing may rewrite
    /// strings and bytes into references (and the throwaway encoding runs in its own namespace).
    /// Everything else goes through the regular encoder.
    fn write_cached_key(
        slf: &Bound<'_, Self>,
        sorted: &SortEntries<'_>,
        entry: &SortEntry<'_>,
    ) -> PyResult<()> {
        if entry.shallow && slf.borrow().encoders.is_none() && !slf.borrow().string_referencing {
            let mut this = slf.borrow_mut();
            let py = slf.py();
            this.write_internal(py, sorted.encoded_of(entry))
        } else {
            Self::encode_value(slf, &entry.key)
        }
    }
}

#[pymethods]
impl CBOREncoder {
    #[new]
    #[pyo3(signature = (
        fp,
        *,
        datetime_as_timestamp = false,
        timezone = None,
        value_sharing = false,
        encoders = None,
        default = None,
        canonical = false,
        date_as_datetime = false,
        string_referencing = false,
        indefinite_containers = false
    ))]
    pub fn new(
        fp: &Bound<'_, PyAny>,
        datetime_as_timestamp: bool,
        timezone: Option<&Bound<'_, PyAny>>,
        value_sharing: bool,
        encoders: Option<&Bound<'_, PyMapping>>,
        default: Option<&Bound<'_, PyAny>>,
        canonical: bool,
        date_as_datetime: bool,
        string_referencing: bool,
        indefinite_containers: bool,
    ) -> PyResult<Self> {
        CBOREncoder::new_internal(
            Some(fp),
            datetime_as_timestamp,
            timezone,
            value_sharing,
            encoders,
            default,
            canonical,
            date_as_datetime,
            string_referencing,
            indefinite_containers,
        )
    }

    #[getter]
    fn fp(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.fp.as_ref().map(|fp| fp.clone_ref(py))
    }

    #[setter]
    fn set_fp(&mut self, fp: &Bound<'_, PyAny>) -> PyResult<()> {
        let result = fp.call_method0("writable");
        if let Ok(writable) = &result
            && writable.is_truthy()?
        {
            // Before replacing the file pointer, flush any pending writes and clear state
            if let Some(existing_fp) = &self.fp
                && !fp.is(existing_fp)
            {
                self.flush(fp.py())?;
                self.shared_containers.clear();
                self.string_references.clear();
                self.bytes_references.clear();
            }

            self.write_method = Some(fp.getattr("write")?.unbind());
            self.fp = Some(fp.clone().unbind());
            Ok(())
        } else {
            let exc = PyValueError::new_err("fp must be a writable file-like object");
            exc.set_cause(fp.py(), result.err());
            Err(exc)
        }
    }

    #[getter]
    fn timezone(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.timezone
            .as_ref()
            .map(|timezone| timezone.clone_ref(py))
    }

    #[setter]
    fn set_timezone(&mut self, timezone: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        if let Some(timezone) = timezone {
            let py = timezone.py();
            if !timezone.is_instance(&TZINFO_TYPE.get(py)?)? {
                return Err(PyErr::new::<PyTypeError, _>(
                    "timezone must be a tzinfo object",
                ));
            }

            self.timezone = Some(timezone.clone().unbind());
        } else {
            self.timezone = None;
        }
        Ok(())
    }

    #[getter]
    fn default(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.default.as_ref().map(|default| default.clone_ref(py))
    }

    #[setter]
    fn set_default(&mut self, default: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        if let Some(default) = default {
            if !default.is_callable() {
                return Err(PyErr::new::<PyTypeError, _>("default must be callable"));
            }

            self.default = Some(default.clone().unbind());
        } else {
            self.default = None;
        }
        Ok(())
    }

    /// Write bytes to the data stream.
    ///
    /// :param buf: the bytes to write
    /// :returns: the number of bytes written
    ///
    /// .. note:: During the encoding of an object, this method may write the given bytes to the
    ///    internal buffer without flushing to the actual output stream. When called outside the
    ///    encoding process, it is equivalent to ``encoder.fp.write(...)``.
    #[pyo3(signature = (buf, /))]
    fn write<'py>(&mut self, py: Python<'py>, buf: Vec<u8>) -> PyResult<usize> {
        if self.encode_depth == 0 {
            if self.write_method.is_none() {
                return Err(PyRuntimeError::new_err("fp not set"));
            }

            assert_eq!(self.buffer.len(), 0, "The buffer should have been empty");
            let write = self.write_method.as_ref().unwrap();
            write.bind(py).call1((&buf,))?.extract()
        } else {
            let buf_len = buf.len();
            self.write_internal(py, &buf)?;
            Ok(buf_len)
        }
    }

    fn encode_value(slf: &Bound<'_, Self>, obj: &Bound<'_, PyAny>) -> PyResult<()> {
        // Look up the Python type object of the object to be encoded
        let py = slf.py();
        let this = slf.borrow();

        if let Some(encoders) = &this.encoders {
            match encoders.bind(py).get_item(obj.get_type()) {
                Ok(encoder) => {
                    drop(this);
                    return encoder.call1((slf, obj)).map(|_| ());
                }
                Err(e) if e.is_instance_of::<PyLookupError>(py) => {}
                Err(e) => return Err(e),
            }
        }

        // Look up the type in the encoders dict, and if no encoder callback was found, check for
        // special types. If all else fails, fall back to the default encoder callback, if one was
        // provided. Otherwise, raise CBOREncoderError.
        drop(this);
        if let Ok(obj) = obj.cast::<PyBytes>() {
            Self::encode_bytes(slf, obj)
        } else if let Ok(obj) = obj.cast::<PyString>() {
            Self::encode_string(slf, obj)
        } else if let Ok(obj) = obj.cast::<PyBool>() {
            Self::encode_bool(slf, obj)
        } else if let Ok(obj) = obj.cast::<PyInt>() {
            Self::encode_int(slf, obj)
        } else if let Ok(obj) = obj.cast::<PyFloat>() {
            Self::encode_float(slf, obj)
        } else if let Ok(obj) = obj.cast::<PyComplex>() {
            Self::encode_complex(slf, obj)
        } else if let Ok(obj) = obj.cast::<PyByteArray>() {
            Self::encode_bytearray(slf, obj)
        } else if obj.is_none() {
            Self::encode_none(slf)
        } else if obj.is_exact_instance_of::<UndefinedType>() {
            Self::encode_undefined(slf)
        } else if let Ok(map) = obj.cast::<PyMapping>() {
            Self::encode_map(slf, map)
        } else if let Ok(sequence) = obj.cast::<PySequence>() {
            Self::encode_array(slf, sequence)
        } else if let Ok(sequence) = obj.cast::<PySet>() {
            Self::encode_set(slf, sequence)
        } else if let Ok(sequence) = obj.cast::<PyFrozenSet>() {
            Self::encode_frozenset(slf, sequence)
        } else if let Ok(simple_value) = obj.cast::<CBORSimpleValue>() {
            Self::encode_simple_value(slf, simple_value)
        } else if let Ok(tag) = obj.cast::<CBORTag>() {
            // Register tags in the shared containers registry so that self-referential tags,
            // which the decoder can construct via tags 28 and 29, are emitted as shared
            // references when value sharing is enabled, and detected as cyclic when it is
            // disabled
            let py = obj.py();
            let tag = tag.borrow();
            let (tag_num, tag_value) = (tag.tag, tag.value.clone_ref(py));
            drop(tag);
            Self::encode_shared(slf, obj, || {
                Self::encode_semantic(slf, tag_num, tag_value.bind(py))
            })
        } else {
            let obj_type = obj.get_type();
            let stdlib_encoders =
                STDLIB_ENCODERS.get_or_try_init(py, || -> PyResult<EncoderLookupVec> {
                    Ok(vec![
                        (
                            py.import("datetime")?
                                .getattr("datetime")?
                                .cast_into()?
                                .unbind(),
                            CBOREncoder::encode_datetime,
                        ),
                        (
                            py.import("datetime")?
                                .getattr("date")?
                                .cast_into()?
                                .unbind(),
                            CBOREncoder::encode_date,
                        ),
                        (
                            py.import("decimal")?
                                .getattr("Decimal")?
                                .cast_into()?
                                .unbind(),
                            CBOREncoder::encode_decimal,
                        ),
                        (
                            py.import("fractions")?
                                .getattr("Fraction")?
                                .cast_into()?
                                .unbind(),
                            CBOREncoder::encode_rational,
                        ),
                        (
                            py.import("uuid")?.getattr("UUID")?.cast_into()?.unbind(),
                            CBOREncoder::encode_uuid,
                        ),
                        (
                            py.import("re")?.getattr("Pattern")?.cast_into()?.unbind(),
                            CBOREncoder::encode_regexp,
                        ),
                        (
                            py.import("ipaddress")?
                                .getattr("IPv4Address")?
                                .cast_into()?
                                .unbind(),
                            CBOREncoder::encode_ipv4_address,
                        ),
                        (
                            py.import("ipaddress")?
                                .getattr("IPv4Network")?
                                .cast_into()?
                                .unbind(),
                            CBOREncoder::encode_ipv4_network,
                        ),
                        (
                            py.import("ipaddress")?
                                .getattr("IPv4Interface")?
                                .cast_into()?
                                .unbind(),
                            CBOREncoder::encode_ipv4_interface,
                        ),
                        (
                            py.import("ipaddress")?
                                .getattr("IPv6Address")?
                                .cast_into()?
                                .unbind(),
                            CBOREncoder::encode_ipv6_address,
                        ),
                        (
                            py.import("ipaddress")?
                                .getattr("IPv6Network")?
                                .cast_into()?
                                .unbind(),
                            CBOREncoder::encode_ipv6_network,
                        ),
                        (
                            py.import("ipaddress")?
                                .getattr("IPv6Interface")?
                                .cast_into()?
                                .unbind(),
                            CBOREncoder::encode_ipv6_interface,
                        ),
                        (
                            py.import("email.mime.text")?
                                .getattr("MIMEText")?
                                .cast_into()?
                                .unbind(),
                            CBOREncoder::encode_mime,
                        ),
                    ])
                })?;
            for (pytype, callback) in stdlib_encoders {
                if obj_type.is(pytype) {
                    return callback(slf, obj);
                }
            }

            let default = slf.borrow().default.as_ref().map(|d| d.clone_ref(py));
            if let Some(default) = default {
                default.call1(py, (slf, obj)).map(|_| ())
            } else {
                Err(CBOREncodeError::new_err(format!(
                    "cannot encode type {obj_type}"
                )))
            }
        }
    }

    /// Encode the given object using CBOR.
    ///
    /// :param obj: the object to encode
    #[pyo3(signature = (obj, /))]
    pub fn encode(slf: &Bound<'_, Self>, obj: &Bound<'_, PyAny>) -> PyResult<()> {
        {
            let mut this = slf.borrow_mut();
            if this.encode_depth > MAX_ENCODE_DEPTH {
                return Err(CBOREncodeValueError::new_err(format!(
                    "maximum encoding depth ({}) exceeded",
                    MAX_ENCODE_DEPTH
                )));
            }
            this.encode_depth += 1;
        }

        let result = Self::encode_value(slf, obj);

        let mut this = slf.borrow_mut();
        this.encode_depth -= 1;
        if this.encode_depth == 0 {
            this.shared_containers.clear();
            this.string_references.clear();
            this.bytes_references.clear();
            if result.is_ok() {
                this.flush(slf.py())?;
            } else {
                // Drop the partial output of the failed item so it does not end up in front of
                // the next item written to the stream
                this.buffer.clear();
            }
        }
        result
    }

    /// Encode the given object to a byte buffer and return its value as bytes.
    ///
    /// This method was intended to be used from the ``default`` hook when an
    /// object needs to be encoded separately from the rest but while still
    /// taking advantage of the shared value registry.
    ///
    /// :param obj: the object to encode
    #[pyo3(signature = (obj, /))]
    pub fn encode_to_bytes<'py>(
        slf: &Bound<'py, Self>,
        obj: &Bound<'py, PyAny>,
    ) -> PyResult<Vec<u8>> {
        let py = slf.py();
        let mut this = slf.borrow_mut();
        let mut write_method: Option<Py<PyAny>> = None;
        let mut buffer: Vec<u8> = Vec::new();
        swap(&mut this.write_method, &mut write_method);
        swap(&mut this.buffer, &mut buffer);
        // The nested encoding must start a new string namespace
        let old_string_namespacing = this.string_namespacing;
        let outer_references = if this.string_referencing {
            this.string_namespacing = true;
            Some((
                take(&mut this.string_references),
                take(&mut this.bytes_references),
            ))
        } else {
            None
        };
        drop(this);

        let result = Self::encode(slf, obj);

        this = slf.borrow_mut();
        this.flush(py)?;
        this.string_namespacing = old_string_namespacing;
        if let Some((strings, bytes)) = outer_references {
            this.string_references = strings;
            this.bytes_references = bytes;
        }
        swap(&mut this.write_method, &mut write_method);
        swap(&mut this.buffer, &mut buffer);
        result.map(|_| buffer)
    }

    /// Takes a key and calculates the length of its optimal byte
    /// representation, along with the representation itself.
    /// This is used as the sorting key in CBOR's canonical representations.
    fn encode_sortable_key<'py>(
        slf: &Bound<'py, Self>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<(usize, Bound<'py, PyAny>)> {
        Self::disable_value_sharing(slf, || {
            Self::disable_string_referencing(slf, || {
                let encoded = Self::encode_to_bytes(slf, key)?;
                let py_bytes = PyBytes::new(slf.py(), encoded.as_slice());
                Ok((encoded.len(), py_bytes.into_any()))
            })
        })
    }

    /// Takes a (key, value) tuple and calculates the length of its optimal byte
    /// representation, along with the representation itself.
    /// This is used as the sorting key in CBOR's canonical representations.
    ///
    /// :param item: a (key, value) tuple
    fn encode_sortable_item<'py>(
        slf: &Bound<'py, Self>,
        item: &Bound<'py, PyTuple>,
    ) -> PyResult<(usize, Bound<'py, PyAny>)> {
        let key = item.get_item(0)?;
        Self::encode_sortable_key(slf, &key)
    }

    fn encode_length(
        &mut self,
        py: Python<'_>,
        major_tag: u8,
        length: Option<u64>,
    ) -> PyResult<()> {
        let major_tag = major_tag << 5;
        match length {
            Some(len) => match len {
                ..24 => self.write_byte(py, major_tag | len as u8),
                24..256 => {
                    self.write_byte(py, major_tag | 24)?;
                    self.write_internal(py, &(len as u8).to_be_bytes())
                }
                256..65536 => {
                    self.write_byte(py, major_tag | 25)?;
                    self.write_internal(py, &(len as u16).to_be_bytes())
                }
                65536..=4294967295 => {
                    self.write_byte(py, major_tag | 26)?;
                    self.write_internal(py, &(len as u32).to_be_bytes())
                }
                _ => {
                    self.write_byte(py, major_tag | 27)?;
                    self.write_internal(py, &len.to_be_bytes())
                }
            },
            None => {
                // Indefinite
                self.write_byte(py, major_tag | 31)
            }
        }
    }

    fn encode_string(slf: &Bound<'_, Self>, obj: &Bound<'_, PyString>) -> PyResult<()> {
        let py = slf.py();
        let string_referencing = slf.borrow().string_referencing;

        // If string referencing is enabled, check if this string already has an index,
        // and emit a string reference instead if it does
        if string_referencing && Self::maybe_stringref(slf, obj)? {
            return Ok(());
        }

        let mut this = slf.borrow_mut();
        let encoded = obj.to_str()?.as_bytes();
        this.encode_length(py, 3, Some(encoded.len() as u64))?;
        this.write_internal(py, encoded)
    }

    fn encode_bytes(slf: &Bound<'_, Self>, obj: &Bound<'_, PyBytes>) -> PyResult<()> {
        let py = slf.py();
        let string_referencing = slf.borrow().string_referencing;

        // If string referencing is enabled, check if this string already has an index,
        // and emit a string reference instead if it does
        if string_referencing && Self::maybe_stringref(slf, obj)? {
            return Ok(());
        }

        let mut this = slf.borrow_mut();
        let bytes = obj.as_bytes();
        this.encode_length(py, 2, Some(bytes.len() as u64))?;
        this.write_internal(py, bytes)
    }

    fn encode_bytearray(slf: &Bound<'_, Self>, obj: &Bound<'_, PyByteArray>) -> PyResult<()> {
        let py = slf.py();
        let string_referencing = slf.borrow().string_referencing;
        let bytes = obj.to_vec();

        // A bytearray is written out as a byte string, so it shares the string reference
        // namespace with bytes objects
        if string_referencing && Self::maybe_stringref(slf, PyBytes::new(py, &bytes).as_any())? {
            return Ok(());
        }

        let mut this = slf.borrow_mut();
        this.encode_length(py, 2, Some(bytes.len() as u64))?;
        this.write_internal(py, &bytes)
    }

    fn encode_array(slf: &Bound<'_, Self>, obj: &Bound<'_, PySequence>) -> PyResult<()> {
        Self::encode_container(slf, obj, || {
            let indefinite_containers = slf.borrow().indefinite_containers;
            slf.borrow_mut().encode_length(
                slf.py(),
                4,
                if !indefinite_containers {
                    Some(obj.len()? as u64)
                } else {
                    None
                },
            )?;

            for value in obj.try_iter()? {
                Self::encode_value(slf, &value?)?;
            }

            if indefinite_containers {
                Self::encode_break(slf)?;
            }
            Ok(())
        })
    }

    fn encode_map(slf: &Bound<'_, Self>, obj: &Bound<'_, PyMapping>) -> PyResult<()> {
        Self::encode_container(slf, obj, || {
            let py = slf.py();
            let indefinite_containers = slf.borrow().indefinite_containers;
            slf.borrow_mut().encode_length(
                py,
                5,
                if !indefinite_containers {
                    Some(obj.len()? as u64)
                } else {
                    None
                },
            )?;

            if !slf.borrow().canonical {
                if let Ok(dict) = obj.cast::<PyDict>() {
                    // Fast path for plain dicts: iterate the dict natively without
                    // materializing .items()
                    for (key, value) in dict.iter() {
                        Self::encode_value(slf, &key)?;
                        Self::encode_value(slf, &value)?;
                    }
                    if indefinite_containers {
                        Self::encode_break(slf)?
                    }
                    return Ok(());
                }
            }

            if slf.borrow().canonical {
                // Reorder keys according to the Canonical CBOR specification, where they are
                // sorted by the length of the CBOR encoded key first, and only then by the
                // lexical order of the encoded bytes. The sorting is done natively in Rust to
                // avoid round-tripping every key through Python's sorted()
                let sorted = if let Ok(dict) = obj.cast::<PyDict>() {
                    Self::collect_sorted_entries(
                        slf,
                        dict.iter().map(|(key, value)| Ok((key, Some(value)))),
                    )?
                } else {
                    let items = obj.call_method0("items")?.try_iter()?;
                    Self::collect_sorted_entries(
                        slf,
                        items.map(|item| {
                            let (key, value): (Bound<'_, PyAny>, Bound<'_, PyAny>) =
                                item?.extract()?;
                            Ok((key, Some(value)))
                        }),
                    )?
                };

                for entry in &sorted.entries {
                    Self::write_cached_key(slf, &sorted, entry)?;
                    Self::encode_value(
                        slf,
                        entry
                            .value
                            .as_ref()
                            .expect("map entries always carry a value"),
                    )?;
                }
            } else {
                for item in obj.call_method0("items")?.try_iter()? {
                    let (key, value): (Bound<'_, PyAny>, Bound<'_, PyAny>) = item?.extract()?;
                    Self::encode_value(slf, &key)?;
                    Self::encode_value(slf, &value)?;
                }
            }

            if indefinite_containers {
                Self::encode_break(slf)?
            }
            Ok(())
        })
    }

    fn encode_break(slf: &Bound<'_, Self>) -> PyResult<()> {
        // Break stop code for indefinite containers
        slf.borrow_mut().write_byte(slf.py(), 0xff)
    }

    fn encode_int(slf: &Bound<'_, Self>, obj: &Bound<'_, PyInt>) -> PyResult<()> {
        let py = slf.py();
        if let Ok(value) = obj.extract::<u64>() {
            slf.borrow_mut().encode_length(py, 0, Some(value))
        } else if let Ok(value) = obj.extract::<i64>() {
            // Negative integers within 64-bit range; encodes -value - 1
            slf.borrow_mut().encode_length(py, 1, Some((!value) as u64))
        } else if obj.ge(18446744073709551616_i128)? {
            let (_, payload) = obj.extract::<BigInt>()?.to_bytes_be();
            let py_payload = PyBytes::new(py, &payload);
            Self::encode_semantic(slf, 2, py_payload.as_any())
        } else if obj.lt(-18446744073709551616_i128)? {
            let mut value = obj.extract::<BigInt>()?;
            value = -value - 1;
            let (_, payload) = value.to_bytes_be();
            let py_payload = PyBytes::new(py, &payload);
            Self::encode_semantic(slf, 3, py_payload.as_any())
        } else if obj.ge(0)? {
            let value: u64 = obj.extract()?;
            slf.borrow_mut().encode_length(py, 0, Some(value))
        } else {
            let value = obj.add(1)?.abs()?.extract::<u64>()?;
            slf.borrow_mut().encode_length(py, 1, Some(value))
        }
    }

    fn encode_bool(slf: &Bound<'_, Self>, obj: &Bound<'_, PyBool>) -> PyResult<()> {
        slf.borrow_mut()
            .write_byte(slf.py(), if obj.is_true() { b'\xf5' } else { b'\xf4' })
    }

    fn encode_none(slf: &Bound<'_, Self>) -> PyResult<()> {
        slf.borrow_mut().write_byte(slf.py(), b'\xf6')
    }

    fn encode_undefined(slf: &Bound<'_, Self>) -> PyResult<()> {
        slf.borrow_mut().write_byte(slf.py(), b'\xf7')
    }

    /// Encode a value with a semantic tag.
    ///
    /// :param tag: a numeric tag value
    /// :param value: the object to be encoded
    fn encode_semantic(slf: &Bound<'_, Self>, tag: u64, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let old_string_referencing = slf.borrow().string_referencing;
        // A nested stringref-namespace (tag 256) starts its own index space, so the outer
        // namespace has to be set aside for the duration of the tagged value and restored
        // afterwards -- otherwise the emitted references index the outer namespace while the
        // decoder resolves them against the inner one.
        let mut outer_references = if tag == 256 {
            let mut this = slf.borrow_mut();
            this.string_referencing = true;
            Some((
                take(&mut this.string_references),
                take(&mut this.bytes_references),
            ))
        } else {
            None
        };
        let mut result = slf.borrow_mut().encode_length(slf.py(), 6, Some(tag));
        if result.is_ok() {
            result = Self::encode(slf, value);
        }
        let mut this = slf.borrow_mut();
        this.string_referencing = old_string_referencing;
        if let Some((strings, bytes)) = outer_references.take() {
            this.string_references = strings;
            this.bytes_references = bytes;
        }
        result
    }

    fn encode_set(slf: &Bound<'_, Self>, obj: &Bound<'_, PySet>) -> PyResult<()> {
        // Semantic tag 258
        if slf.borrow().canonical {
            Self::encode_canonical_set(slf, obj)
        } else {
            let tuple = PyTuple::new(slf.py(), obj)?;
            Self::encode_semantic(slf, 258, tuple.as_any())
        }
    }

    fn encode_frozenset(slf: &Bound<'_, Self>, obj: &Bound<'_, PyFrozenSet>) -> PyResult<()> {
        // Semantic tag 258
        if slf.borrow().canonical {
            Self::encode_canonical_set(slf, obj)
        } else {
            let tuple = PyTuple::new(slf.py(), obj)?;
            Self::encode_semantic(slf, 258, tuple.as_any())
        }
    }

    /// Encode a set or frozenset in canonical order (semantic tag 258).
    ///
    /// The elements are sorted natively in Rust by their encoded CBOR representation instead of
    /// round-tripping them through Python's sorted(), then streamed directly into the output as
    /// the body of tag 258. This produces the exact same bytes as wrapping a sorted list in
    /// :meth:`encode_semantic` (including the optional string namespace tag, indefinite length
    /// handling and value sharing bookkeeping) without allocating a throwaway list.
    fn encode_canonical_set(slf: &Bound<'_, Self>, obj: &Bound<'_, PyAny>) -> PyResult<()> {
        let sorted =
            Self::collect_sorted_entries(slf, obj.try_iter()?.map(|element| Ok((element?, None))))?;

        // Replicate encode_semantic(slf, 258, ...): open a fresh string reference namespace
        // when string referencing is enabled
        let old_string_referencing = slf.borrow().string_referencing;
        let mut outer_references = if slf.borrow().string_referencing {
            let mut this = slf.borrow_mut();
            this.string_referencing = true;
            Some((
                take(&mut this.string_references),
                take(&mut this.bytes_references),
            ))
        } else {
            None
        };

        let result = (|| {
            slf.borrow_mut().encode_length(slf.py(), 6, Some(258))?;

            // In the previous implementation the sorted list was a fresh container, which
            // opens a new string reference namespace (tag 256) when string namespacing is
            // active. Emit that tag here, then mirror the value sharing handling of
            // encode_container with namespacing disabled so it is not emitted twice
            if slf.borrow().string_namespacing {
                slf.borrow_mut().encode_length(slf.py(), 6, Some(256))?;
            }

            Self::disable_string_namespacing(slf, || {
                Self::encode_shared(slf, obj, || {
                    let indefinite_containers = slf.borrow().indefinite_containers;
                    slf.borrow_mut().encode_length(
                        slf.py(),
                        4,
                        if !indefinite_containers {
                            Some(sorted.entries.len() as u64)
                        } else {
                            None
                        },
                    )?;

                    for entry in &sorted.entries {
                        Self::write_cached_key(slf, &sorted, entry)?;
                    }

                    if indefinite_containers {
                        Self::encode_break(slf)?;
                    }
                    Ok(())
                })
            })
        })();

        let mut this = slf.borrow_mut();
        this.string_referencing = old_string_referencing;
        if let Some((strings, bytes)) = outer_references.take() {
            this.string_references = strings;
            this.bytes_references = bytes;
        }
        drop(this);
        result
    }

    //
    // Semantic decoders (major tag 6)
    //

    fn encode_datetime(slf: &Bound<'_, Self>, obj: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = slf.py();

        let inner_encode_datetime = |aware_datetime: &Bound<'_, PyAny>| -> PyResult<()> {
            let datetime_as_timestamp = slf.borrow().datetime_as_timestamp;
            match datetime_as_timestamp {
                false => {
                    let formatted = aware_datetime
                        .call_method0(intern!(py, "isoformat"))?
                        .call_method1(
                            intern!(py, "replace"),
                            (intern!(py, "+00:00"), intern!(py, "Z")),
                        )?;
                    Self::encode_semantic(slf, 0, formatted.as_any())
                }
                true => {
                    let py_timestamp = aware_datetime.call_method0(intern!(py, "timestamp"))?;

                    // If the timestamp can be converted to an integer without loss, encode that
                    // integer instead
                    let timestamp_float: f64 = py_timestamp.extract()?;
                    let timestamp_int: i64 = timestamp_float as i64;
                    let arg: Bound<'_, PyAny> = if timestamp_int as f64 == timestamp_float {
                        PyInt::new(py, timestamp_int).into_any()
                    } else {
                        py_timestamp
                    };
                    Self::encode_semantic(slf, 1, &arg)
                }
            }
        };

        if obj.getattr("tzinfo")?.is_none() {
            // value is a naive datetime (no time zone)
            let timezone = slf.borrow().timezone.as_ref().map(|tz| tz.clone_ref(py));
            match timezone {
                Some(timezone) => {
                    let kwargs = PyDict::new(py);
                    kwargs.set_item("tzinfo", timezone)?;
                    let value = obj.call_method("replace", (), Some(&kwargs))?;
                    inner_encode_datetime(&value)
                }
                None => Err(CBOREncodeError::new_err(
                    "naive datetime encountered and no default timezone has been set",
                )),
            }
        } else {
            inner_encode_datetime(obj)
        }
    }

    fn encode_date(slf: &Bound<'_, Self>, obj: &Bound<'_, PyAny>) -> PyResult<()> {
        // Semantic tag 100
        let (date_as_datetime, datetime_as_timestamp) = {
            let this = slf.borrow();
            (this.date_as_datetime, this.datetime_as_timestamp)
        };

        if date_as_datetime {
            // Encode a datetime with a zeroed-out time portion
            let py = slf.py();
            let time_zero = ZERO_TIME.get_or_try_init(py, || {
                Ok::<_, PyErr>(py.import("datetime")?.getattr("time")?.call0()?.unbind())
            })?;
            let value = DATETIME_COMBINE_FUNC.get(py)?.call1((obj, time_zero))?;
            Self::encode_datetime(slf, &value)
        } else if datetime_as_timestamp {
            // Encode a date as a number of days since the Unix epoch
            // The baseline has to be adjusted as date.toordinal() returns the number of days from
            // the beginning of the ISO calendar
            let days_since_epoch: i32 = obj.call_method0("toordinal")?.extract()?;
            let adjusted_delta = PyInt::new(slf.py(), days_since_epoch - 719163);
            Self::encode_semantic(slf, 100, &adjusted_delta)
        } else {
            let datestring = obj.call_method0("isoformat")?;
            Self::encode_semantic(slf, 1004, &datestring)
        }
    }

    fn encode_rational(slf: &Bound<'_, Self>, obj: &Bound<'_, PyAny>) -> PyResult<()> {
        // Semantic tag 30
        let numerator = obj.getattr("numerator")?;
        let denominator = obj.getattr("denominator")?;
        Self::disable_value_sharing(slf, || {
            let tuple = PyTuple::new(slf.py(), &[numerator, denominator])?;
            Self::encode_semantic(slf, 30, &tuple)
        })
    }

    fn encode_regexp(slf: &Bound<'_, Self>, obj: &Bound<'_, PyAny>) -> PyResult<()> {
        // Semantic tag 35
        let pattern = obj.getattr("pattern")?;
        Self::encode_semantic(slf, 35, &pattern)
    }

    fn encode_mime(slf: &Bound<'_, Self>, obj: &Bound<'_, PyAny>) -> PyResult<()> {
        // Semantic tag 36
        let string = obj.call_method0("as_string")?;
        Self::encode_semantic(slf, 36, &string)
    }

    fn encode_uuid(slf: &Bound<'_, Self>, obj: &Bound<'_, PyAny>) -> PyResult<()> {
        // Semantic tag 37
        let bytes = obj.getattr("bytes")?;
        Self::encode_semantic(slf, 37, &bytes)
    }

    fn encode_decimal(slf: &Bound<'_, Self>, obj: &Bound<'_, PyAny>) -> PyResult<()> {
        if obj.call_method0("is_nan")?.is_truthy()? {
            slf.borrow_mut()
                .write_internal(slf.py(), &[0xf9, 0x7e, 0x00])
        } else if obj.call_method0("is_infinite")?.is_truthy()? {
            let signed = obj.call_method0("is_signed")?.is_truthy()?;
            let middle = if signed { 0xfc } else { 0x7c };
            slf.borrow_mut()
                .write_internal(slf.py(), &[0xf9, middle, 0x00])
        } else {
            let py = slf.py();
            let decimal: BigDecimal = obj.extract()?;
            let (digits, exp) = decimal.as_bigint_and_exponent();
            let py_exp = (-exp).into_bound_py_any(py)?;
            let py_digits = digits.into_bound_py_any(py)?;
            let parts = PyTuple::new(py, &[py_exp, py_digits])?;
            Self::encode_semantic(slf, 4, &parts)
        }
    }

    fn encode_ipv4_address(slf: &Bound<'_, Self>, obj: &Bound<'_, PyAny>) -> PyResult<()> {
        // Semantic tag 52
        Self::encode_semantic(slf, 52, &obj.getattr("packed")?)
    }

    fn encode_ipv4_network(slf: &Bound<'_, Self>, obj: &Bound<'_, PyAny>) -> PyResult<()> {
        // Semantic tag 52
        let packed_addr = obj
            .getattr("network_address")?
            .getattr("packed")?
            .call_method1("rstrip", (b"\x00",))?;
        let prefixlen = obj.getattr("prefixlen")?;
        let elements = PyTuple::new(slf.py(), &[prefixlen, packed_addr])?;
        Self::encode_semantic(slf, 52, &elements)
    }

    fn encode_ipv4_interface(slf: &Bound<'_, Self>, obj: &Bound<'_, PyAny>) -> PyResult<()> {
        // Semantic tag 52
        let packed_addr = obj.getattr("packed")?;
        let prefixlen = obj.getattr("network")?.getattr("prefixlen")?;
        let elements = PyTuple::new(slf.py(), [packed_addr, prefixlen])?;
        Self::encode_semantic(slf, 52, &elements)
    }

    fn encode_ipv6_address(slf: &Bound<'_, Self>, obj: &Bound<'_, PyAny>) -> PyResult<()> {
        // Semantic tag 54
        let packed_addr = obj.getattr("packed")?;
        let scope_id = obj.getattr("scope_id")?;
        if scope_id.is_none() {
            Self::encode_semantic(slf, 54, &obj.getattr("packed")?)
        } else {
            // Scoped (addr, prefixlen, scope ID)
            let scope_id = scope_id.str()?;
            let none = PyNone::get(slf.py());
            let elements = PyTuple::new(
                slf.py(),
                [&packed_addr, &none, &scope_id.encode_utf8()?.into_any()],
            )?;
            Self::encode_semantic(slf, 54, &elements)
        }
    }

    fn encode_ipv6_network(slf: &Bound<'_, Self>, obj: &Bound<'_, PyAny>) -> PyResult<()> {
        // Semantic tag 54
        let py = slf.py();
        let packed_addr = obj
            .getattr("network_address")?
            .getattr("packed")?
            .call_method1("rstrip", (b"\x00",))?;
        let prefixlen = obj.getattr("prefixlen")?;
        let elements = PyTuple::new(py, [prefixlen, packed_addr])?;
        Self::encode_semantic(slf, 54, &elements)
    }

    fn encode_ipv6_interface(slf: &Bound<'_, Self>, obj: &Bound<'_, PyAny>) -> PyResult<()> {
        // Semantic tag 54
        let packed_addr = obj.getattr("packed")?;
        let prefixlen = obj.getattr("network")?.getattr("prefixlen")?;
        let scope_id = obj.getattr("scope_id")?;
        let elements = PyList::new(slf.py(), [packed_addr, prefixlen])?;
        if !scope_id.is_none() {
            elements.append(scope_id.cast_into::<PyString>()?.encode_utf8()?)?;
        }
        Self::encode_semantic(slf, 54, &elements)
    }

    //
    // Special encoders (major tag 7)
    //

    fn encode_simple_value(
        slf: &Bound<'_, Self>,
        obj: &Bound<'_, CBORSimpleValue>,
    ) -> PyResult<()> {
        let py = slf.py();
        let value = obj.get().0;
        if value < 24 {
            slf.borrow_mut().write_byte(py, 0xe0 | value)
        } else {
            slf.borrow_mut().write_internal(py, &[0xf8, value])
        }
    }

    fn encode_float(slf: &Bound<'_, Self>, obj: &Bound<'_, PyFloat>) -> PyResult<()> {
        let py = slf.py();
        let value = obj.extract::<f64>()?;
        if value.is_nan() {
            slf.borrow_mut().write_internal(py, &[0xf9, 0x7e, 0x00])
        } else if value.is_infinite() {
            let middle = if value.is_sign_positive() { 0x7c } else { 0xfc };
            slf.borrow_mut().write_internal(py, &[0xf9, middle, 0x00])
        } else {
            if slf.borrow().canonical {
                // Find the shortest form that did not lose precision with the cast
                let value_32 = value as f32;
                if value_32 as f64 == value {
                    let value_16 = f16::from_f32(value_32);
                    return if value_16.to_f32() == value_32 {
                        slf.borrow_mut().write_byte(py, 0xf9)?;
                        slf.borrow_mut().write_internal(py, &value_16.to_be_bytes())
                    } else {
                        slf.borrow_mut().write_byte(py, 0xfa)?;
                        slf.borrow_mut().write_internal(py, &value_32.to_be_bytes())
                    };
                }
            }
            slf.borrow_mut().write_byte(py, 0xfb)?;
            slf.borrow_mut().write_internal(py, &value.to_be_bytes())
        }
    }

    fn encode_complex(slf: &Bound<'_, Self>, obj: &Bound<'_, PyComplex>) -> PyResult<()> {
        let tuple = PyTuple::new(slf.py(), [obj.real(), obj.imag()])?;
        Self::encode_semantic(slf, 43000, tuple.as_any())
    }
}
