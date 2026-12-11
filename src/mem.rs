//! Process memory readings for build and load reports.
//!
//! Two numbers, because they answer different questions about a process
//! that memory-maps large files:
//!
//! - [`peak_rss_bytes`]: the most physical memory the process ever had
//!   mapped, **including pages of mapped files**. Those pages belong to the
//!   page cache: the OS can drop them at any time without swapping, so a
//!   large RSS from a mapped file is not memory pressure.
//! - [`footprint`] (macOS): the memory the process is charged for, i.e.
//!   what only it holds: heap, stacks, dirty pages. Clean file-backed pages
//!   are not counted. This is the number that has to fit in RAM.

/// Peak resident set size of this process so far, in bytes
/// (`getrusage(RUSAGE_SELF).ru_maxrss`), or 0 if the call fails.
pub fn peak_rss_bytes() -> u64 {
    // SAFETY: `rusage` is a plain C struct of integers, for which all-zero
    // bytes are a valid value; `getrusage` only writes into the struct we
    // pass and reads nothing else.
    let usage = unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut usage) != 0 {
            return 0;
        }
        usage
    };
    // The unit differs: bytes on macOS, kilobytes on Linux.
    let scale = if cfg!(target_os = "macos") { 1 } else { 1024 };
    usage.ru_maxrss.max(0) as u64 * scale
}

/// `(current, lifetime peak)` physical footprint in bytes, where the OS
/// reports it (macOS: `proc_pid_rusage`, the figure Activity Monitor shows
/// as "Memory"). `None` elsewhere.
pub fn footprint() -> Option<(u64, u64)> {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: `rusage_info_v4` is a plain C struct of integers (zeroed
        // is valid). `proc_pid_rusage` with flavor `RUSAGE_INFO_V4` writes
        // exactly one such struct through the pointer, which is the cast
        // the C API prescribes (`rusage_info_t` is `void *`).
        let info = unsafe {
            let mut info: libc::rusage_info_v4 = std::mem::zeroed();
            let buffer = (&mut info as *mut libc::rusage_info_v4).cast();
            if libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V4, buffer) != 0 {
                return None;
            }
            info
        };
        Some((info.ri_phys_footprint, info.ri_lifetime_max_phys_footprint))
    }
    #[cfg(not(target_os = "macos"))]
    None
}

/// `bytes` as gibibytes with two decimals, e.g. `2.07 GiB`.
pub fn gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / (1u64 << 30) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readings_are_plausible() {
        let before = peak_rss_bytes();
        // A running test binary has at least a megabyte resident and far
        // less than a terabyte.
        assert!(before > 1 << 20 && before < 1 << 40, "{before}");
        // Touch 64 MB: the peak cannot go down, and the footprint (where
        // available) must have seen it.
        let block = vec![1u8; 64 << 20];
        assert!(std::hint::black_box(&block).iter().step_by(4096).all(|&b| b == 1));
        assert!(peak_rss_bytes() >= before);
        if let Some((current, peak)) = footprint() {
            assert!(peak >= current && peak >= 64 << 20, "{current} {peak}");
        }
        assert_eq!(gib(3 << 29), "1.50 GiB");
    }
}
