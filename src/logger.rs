use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Mutex;

/// Thread-safe logger that NEVER writes to stdout (stdout is reserved exclusively
/// for the Speech Dispatcher text protocol).
pub struct Logger {
    name: &'static str,
    level: AtomicU8,
    debug_file: Mutex<Option<File>>,
}

impl Logger {
    pub fn new(level: u8) -> Self {
        Self::with_name("sd_wyoming", level)
    }

    pub fn with_name(name: &'static str, level: u8) -> Self {
        Self {
            name,
            level: AtomicU8::new(level),
            debug_file: Mutex::new(None),
        }
    }

    pub fn set_level(&self, level: u8) {
        self.level.store(level, Ordering::Relaxed);
    }

    pub fn level(&self) -> u8 {
        self.level.load(Ordering::Relaxed)
    }

    pub fn enable_debug_file(&self, path: &str) -> std::io::Result<()> {
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        let mut guard = self.debug_file.lock().unwrap();
        *guard = Some(file);
        Ok(())
    }

    pub fn disable_debug_file(&self) {
        let mut guard = self.debug_file.lock().unwrap();
        *guard = None;
    }

    /// Speech Dispatcher log levels:
    /// 0 = off, 1 = error, 2 = warning, 3 = info, 4 = debug, 5 = trace
    pub fn log(&self, msg_level: u8, tag: &str, msg: &str) {
        let mut wrote_file = false;
        if let Ok(mut guard) = self.debug_file.lock() {
            if let Some(ref mut f) = *guard {
                let _ = writeln!(f, "[{}][{}] {}", self.name, tag, msg);
                let _ = f.flush();
                wrote_file = true;
            }
        }
        if msg_level <= self.level.load(Ordering::Relaxed) || (wrote_file && msg_level <= 1) {
            eprintln!("[{}][{}] {}", self.name, tag, msg);
        }
    }

    pub fn error(&self, msg: &str) {
        self.log(1, "ERR", msg);
    }

    pub fn warn(&self, msg: &str) {
        self.log(2, "WARN", msg);
    }

    pub fn info(&self, msg: &str) {
        self.log(3, "INFO", msg);
    }

    pub fn debug(&self, msg: &str) {
        self.log(4, "DBG", msg);
    }
}
