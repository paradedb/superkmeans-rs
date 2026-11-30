//! Process-level observations for the tests that ask where work ran: CPU time
//! per thread and for the process, and the number of OS threads.
//!
//! All of them watch the whole process, so a file that uses them holds one
//! test: a second test running beside it would be counted too.

use std::time::Instant;

#[repr(C)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: i64,
}

unsafe extern "C" {
    fn clock_gettime(clock: i32, ts: *mut Timespec) -> i32;
}

const CLOCK_PROCESS_CPUTIME_ID: i32 = if cfg!(target_os = "macos") { 12 } else { 2 };
const CLOCK_THREAD_CPUTIME_ID: i32 = if cfg!(target_os = "macos") { 16 } else { 3 };

fn cpu_secs(clock: i32) -> f64 {
    let mut ts = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    let rc = unsafe { clock_gettime(clock, &mut ts) };
    assert_eq!(rc, 0, "clock_gettime failed");
    ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
}

/// CPU seconds this process has used, summed over all of its threads.
pub fn process_cpu_secs() -> f64 {
    cpu_secs(CLOCK_PROCESS_CPUTIME_ID)
}

/// CPU seconds the calling thread has used.
pub fn thread_cpu_secs() -> f64 {
    cpu_secs(CLOCK_THREAD_CPUTIME_ID)
}

/// CPU seconds each thread of `pool` has used, by thread index.
pub fn pool_cpu_secs(pool: &rayon::ThreadPool) -> Vec<f64> {
    pool.broadcast(|_| thread_cpu_secs())
}

/// Average number of cores the process kept busy while `work` ran.
pub fn cores_busy(work: impl FnOnce()) -> f64 {
    let (cpu, wall) = (process_cpu_secs(), Instant::now());
    work();
    (process_cpu_secs() - cpu) / wall.elapsed().as_secs_f64()
}

/// Number of OS threads in this process.
#[cfg(target_os = "linux")]
pub fn os_threads() -> usize {
    let status = std::fs::read_to_string("/proc/self/status").expect("read /proc/self/status");
    let threads = status
        .lines()
        .find_map(|line| line.strip_prefix("Threads:"))
        .expect("/proc/self/status has no Threads line");
    threads.trim().parse().expect("thread count")
}

/// Number of OS threads in this process.
#[cfg(target_os = "macos")]
pub fn os_threads() -> usize {
    unsafe extern "C" {
        static mach_task_self_: u32;
        fn task_threads(task: u32, threads: *mut *mut u32, count: *mut u32) -> i32;
        fn mach_port_deallocate(task: u32, name: u32) -> i32;
        fn vm_deallocate(task: u32, address: usize, size: usize) -> i32;
    }

    let mut threads: *mut u32 = std::ptr::null_mut();
    let mut count = 0_u32;
    // The kernel hands back an array of thread ports, which this releases.
    unsafe {
        let task = mach_task_self_;
        assert_eq!(task_threads(task, &mut threads, &mut count), 0);
        for &port in std::slice::from_raw_parts(threads, count as usize) {
            mach_port_deallocate(task, port);
        }
        vm_deallocate(task, threads as usize, count as usize * size_of::<u32>());
    }
    count as usize
}
