//! Minimal zero-dependency safetensors parser + POSIX mmap for Apple Silicon zero-copy UMA.
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::os::unix::io::AsRawFd;
use std::path::Path;

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_start: usize, // absolute byte offset inside safetensors file!
    pub data_len: usize,
}

pub struct MmapSafetensors {
    pub ptr: *mut u8,
    pub mapped_len: usize,
    pub file_len: usize,
    pub tensors: HashMap<String, TensorInfo>,
    _file: File,
}

extern "C" {
    fn mmap(
        addr: *mut std::ffi::c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
}

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;
const MAP_FAILED: *mut std::ffi::c_void = !0usize as *mut std::ffi::c_void;

impl Drop for MmapSafetensors {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.mapped_len > 0 {
            unsafe {
                munmap(self.ptr as *mut std::ffi::c_void, self.mapped_len);
            }
        }
    }
}

impl MmapSafetensors {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let mut f = File::open(path.as_ref()).map_err(|e| format!("open failed: {}", e))?;
        let file_len = f.metadata().map_err(|e| e.to_string())?.len() as usize;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf).map_err(|e| e.to_string())?;
        let hdr_len = u64::from_le_bytes(len_buf) as usize;
        let mut hdr_bytes = vec![0u8; hdr_len];
        f.read_exact(&mut hdr_bytes).map_err(|e| e.to_string())?;
        let hdr_str = String::from_utf8(hdr_bytes).map_err(|e| e.to_string())?;
        let data_base = 8 + hdr_len;
        let tensors = parse_safetensors_header(&hdr_str, data_base)?;

        // Round mapped length up to Apple Silicon 16 KB page boundary so Metal bytesNoCopy succeeds!
        let page = 16384usize;
        let mapped_len = (file_len + page - 1) & !(page - 1);
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                mapped_len,
                PROT_READ,
                MAP_PRIVATE,
                f.as_raw_fd(),
                0,
            )
        };
        if ptr == MAP_FAILED {
            return Err("mmap failed".to_string());
        }
        Ok(Self {
            ptr: ptr as *mut u8,
            mapped_len,
            file_len,
            tensors,
            _file: f,
        })
    }

    pub fn get(&self, name: &str) -> Result<&TensorInfo, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor {}", name))
    }

    #[allow(dead_code)]
    pub fn slice(&self, name: &str) -> Result<&[u8], String> {
        let t = self.get(name)?;
        unsafe { Ok(std::slice::from_raw_parts(self.ptr.add(t.data_start), t.data_len)) }
    }
}

// Tiny strict JSON parser for safetensors header (zero external crates!)
struct Js<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Js<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\n' | b'\r' | b'\t') {
            self.i += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.b.get(self.i).copied()
    }
    fn expect(&mut self, c: u8) -> Result<(), String> {
        self.skip_ws();
        if self.b.get(self.i) == Some(&c) {
            self.i += 1;
            Ok(())
        } else {
            Err(format!("expected '{}' at byte {}", c as char, self.i))
        }
    }
    fn parse_str(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut s = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' {
                return Ok(s);
            }
            if c == b'\\' {
                let esc = *self.b.get(self.i).ok_or("eof in escape")?;
                self.i += 1;
                s.push(esc as char);
            } else {
                s.push(c as char);
            }
        }
        Err("unterminated string".to_string())
    }
    fn parse_usize(&mut self) -> Result<usize, String> {
        self.skip_ws();
        let start = self.i;
        while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
            self.i += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|e| e.to_string())?;
        s.parse::<usize>().map_err(|e| format!("bad int '{}': {}", s, e))
    }
    fn skip_value(&mut self) -> Result<(), String> {
        match self.peek().ok_or("eof")? {
            b'"' => {
                self.parse_str()?;
                Ok(())
            }
            b'{' => {
                self.i += 1;
                if self.peek() == Some(b'}') {
                    self.i += 1;
                    return Ok(());
                }
                loop {
                    self.parse_str()?;
                    self.expect(b':')?;
                    self.skip_value()?;
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b'}') => {
                            self.i += 1;
                            return Ok(());
                        }
                        _ => return Err("bad object".to_string()),
                    }
                }
            }
            b'[' => {
                self.i += 1;
                if self.peek() == Some(b']') {
                    self.i += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value()?;
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b']') => {
                            self.i += 1;
                            return Ok(());
                        }
                        _ => return Err("bad array".to_string()),
                    }
                }
            }
            _ => {
                while self.i < self.b.len()
                    && !matches!(self.b[self.i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t')
                {
                    self.i += 1;
                }
                Ok(())
            }
        }
    }
    fn parse_usize_array(&mut self) -> Result<Vec<usize>, String> {
        self.expect(b'[')?;
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_usize()?);
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(out);
                }
                _ => return Err("bad usize array".to_string()),
            }
        }
    }
}

fn parse_safetensors_header(hdr: &str, data_base: usize) -> Result<HashMap<String, TensorInfo>, String> {
    let mut j = Js { b: hdr.as_bytes(), i: 0 };
    j.expect(b'{')?;
    let mut map = HashMap::new();
    if j.peek() == Some(b'}') {
        return Ok(map);
    }
    loop {
        let name = j.parse_str()?;
        j.expect(b':')?;
        if name == "__metadata__" {
            j.skip_value()?;
        } else {
            j.expect(b'{')?;
            let mut dtype = String::new();
            let mut shape = Vec::new();
            let mut offs = Vec::new();
            loop {
                let k = j.parse_str()?;
                j.expect(b':')?;
                match k.as_str() {
                    "dtype" => dtype = j.parse_str()?,
                    "shape" => shape = j.parse_usize_array()?,
                    "data_offsets" => offs = j.parse_usize_array()?,
                    _ => j.skip_value()?,
                }
                match j.peek() {
                    Some(b',') => j.i += 1,
                    Some(b'}') => {
                        j.i += 1;
                        break;
                    }
                    _ => return Err(format!("bad tensor obj {}", name)),
                }
            }
            if offs.len() != 2 {
                return Err(format!("bad data_offsets for {}", name));
            }
            map.insert(
                name,
                TensorInfo {
                    dtype,
                    shape,
                    data_start: data_base + offs[0],
                    data_len: offs[1] - offs[0],
                },
            );
        }
        match j.peek() {
            Some(b',') => j.i += 1,
            Some(b'}') => break,
            _ => return Err("bad top-level safetensors header".to_string()),
        }
    }
    Ok(map)
}
