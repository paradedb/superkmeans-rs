//! Where work runs: on the calling thread, or on a Rayon pool the caller chose.
//!
//! Nothing in this crate starts a thread or wakes Rayon's global pool unless
//! it was asked to. Three types carry that:
//!
//! * [`Parallelism`] is the setting on a model's config. Its default,
//!   [`Parallelism::Sequential`], computes on the thread that calls the model.
//! * [`Exec`] is what one kernel call is told: stay on this thread, or fan
//!   out over the Rayon pool this thread is already in.
//! * `Loop` is how a kernel writes a loop once and has it run either way.

use std::num::NonZeroUsize;
use std::sync::Arc;

use rayon::iter::MaxLen;
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};

/// Where a model computes, set through
/// [`SuperKMeansConfig::parallelism`](crate::SuperKMeansConfig::parallelism).
///
/// ```
/// use std::sync::Arc;
/// use superkmeans::{Parallelism, SuperKMeans, SuperKMeansConfig, rayon};
///
/// let model = |parallelism| {
///     SuperKMeans::with_config(
///         64,
///         SuperKMeansConfig {
///             parallelism,
///             ..Default::default()
///         },
///     )
/// };
///
/// // The default: no threads, no Rayon.
/// let sequential = model(Parallelism::Sequential);
/// // A pool of four threads that this one model owns.
/// let owned = model(Parallelism::threads(4));
/// // One pool, built by the caller, that any number of models compute on.
/// let pool = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap());
/// let (first, second) = (
///     model(Parallelism::Pool(Arc::clone(&pool))),
///     model(Parallelism::Pool(pool)),
/// );
/// ```
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub enum Parallelism {
    /// Compute on the calling thread.
    ///
    /// The model starts no threads and never enters a Rayon pool, the global
    /// one included, even when the calling thread is a Rayon worker. Callers
    /// on different threads run independently, one core each.
    #[default]
    Sequential,
    /// Compute on a pool of this many threads, built with the model and
    /// dropped with it.
    ///
    /// Every model built from the config gets a pool of its own. The count is
    /// taken as given: `RAYON_NUM_THREADS` does not apply.
    ///
    /// One thread is not [`Self::Sequential`]. The work moves to the pool's
    /// thread, so any number of concurrent callers share one core.
    Threads(NonZeroUsize),
    /// Compute on the caller's pool.
    ///
    /// The model starts no threads. Models holding the same pool share its
    /// threads, as do concurrent callers of one model.
    Pool(Arc<ThreadPool>),
}

impl Parallelism {
    /// [`Self::Threads`] with `n` threads.
    ///
    /// # Panics
    ///
    /// Panics if `n` is zero. For the calling thread alone, use
    /// [`Self::Sequential`].
    #[track_caller]
    pub fn threads(n: usize) -> Self {
        Self::Threads(NonZeroUsize::new(n).expect("a thread pool needs at least one thread"))
    }

    /// [`Self::Threads`] with one thread per CPU the process may use, as
    /// [`std::thread::available_parallelism`] counts them, or one thread
    /// when that is unknown.
    pub fn available() -> Self {
        Self::Threads(std::thread::available_parallelism().unwrap_or(NonZeroUsize::MIN))
    }

    /// The pool a model with this setting computes on, started here for
    /// [`Self::Threads`].
    ///
    /// # Panics
    ///
    /// Panics if the operating system refuses the threads.
    pub(crate) fn pool(&self) -> Option<Arc<ThreadPool>> {
        match self {
            Self::Sequential => None,
            Self::Threads(n) => {
                let pool = ThreadPoolBuilder::new()
                    .num_threads(n.get())
                    .thread_name(|index| format!("superkmeans-{index}"))
                    .build()
                    .expect("failed to start the SuperKMeans thread pool");
                Some(Arc::new(pool))
            }
            Self::Pool(pool) => Some(Arc::clone(pool)),
        }
    }
}

/// How one kernel call runs its loops.
///
/// The models pass [`Exec::Parallel`] only from inside their own pool. The
/// model-less entry points ([`assign`](crate::assign),
/// [`SoarAssigner`](crate::SoarAssigner), [`make_blobs`](crate::make_blobs))
/// take [`Exec::current`], so they follow the thread that calls them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exec {
    /// Every loop runs on the calling thread.
    Sequential,
    /// Loops fan out over the Rayon pool the calling thread is in, which is
    /// the global pool for a thread in none. Inputs too small to repay the
    /// dispatch still run on the calling thread.
    Parallel,
}

impl Exec {
    /// [`Exec::Parallel`] on a multi-thread Rayon worker, [`Exec::Sequential`]
    /// on a one-thread pool or outside any pool.
    ///
    /// Asking does not start Rayon's global pool.
    pub fn current() -> Self {
        if rayon::current_thread_index().is_some() && rayon::current_num_threads() > 1 {
            Self::Parallel
        } else {
            Self::Sequential
        }
    }

    /// A loop over `slice` in chunks of `size` elements, the last one shorter
    /// when `size` does not divide the length.
    pub(crate) fn chunks_mut<T: Send>(
        self,
        slice: &mut [T],
        size: usize,
    ) -> Loop<std::slice::ChunksMut<'_, T>, rayon::slice::ChunksMut<'_, T>> {
        match self {
            Self::Sequential => Loop::Sequential(slice.chunks_mut(size)),
            Self::Parallel => Loop::Parallel(slice.par_chunks_mut(size)),
        }
    }

    /// A loop over the elements of `slice`.
    pub(crate) fn iter_mut<T: Send>(
        self,
        slice: &mut [T],
    ) -> Loop<std::slice::IterMut<'_, T>, rayon::slice::IterMut<'_, T>> {
        match self {
            Self::Sequential => Loop::Sequential(slice.iter_mut()),
            Self::Parallel => Loop::Parallel(slice.par_iter_mut()),
        }
    }

    /// A loop over the elements of `slice`, each a Rayon task of its own: for
    /// elements that take long enough, and differ enough in how long, that no
    /// thread should be handed several at once.
    pub(crate) fn tasks<T: Send>(
        self,
        slice: &mut [T],
    ) -> Loop<std::slice::IterMut<'_, T>, MaxLen<rayon::slice::IterMut<'_, T>>> {
        match self {
            Self::Sequential => Loop::Sequential(slice.iter_mut()),
            Self::Parallel => Loop::Parallel(slice.par_iter_mut().with_max_len(1)),
        }
    }
}

/// One loop over disjoint pieces of some slices, written once and run by
/// whichever [`Exec`] built it.
///
/// Both variants visit the same items and hand each to the same body, so a
/// loop whose items are independent gives the same result either way. That
/// is what keeps sequential and parallel runs bit-identical.
///
/// The adapters mirror the iterator methods of the same names. Zipping takes
/// the slice itself, so the two sides of a zip cannot disagree about how
/// they run.
pub(crate) enum Loop<S, P> {
    Sequential(S),
    Parallel(P),
}

impl<S, P> Loop<S, P>
where
    S: Iterator,
    P: IndexedParallelIterator<Item = S::Item>,
{
    /// Pair each item with the next chunk of `size` elements of `slice`.
    pub(crate) fn zip_chunks_mut<'a, T: Send>(
        self,
        slice: &'a mut [T],
        size: usize,
    ) -> Loop<
        std::iter::Zip<S, std::slice::ChunksMut<'a, T>>,
        rayon::iter::Zip<P, rayon::slice::ChunksMut<'a, T>>,
    > {
        match self {
            Self::Sequential(items) => Loop::Sequential(items.zip(slice.chunks_mut(size))),
            Self::Parallel(items) => Loop::Parallel(items.zip(slice.par_chunks_mut(size))),
        }
    }

    /// Pair each item with the next element of `slice`.
    pub(crate) fn zip_iter_mut<'a, T: Send>(
        self,
        slice: &'a mut [T],
    ) -> Loop<
        std::iter::Zip<S, std::slice::IterMut<'a, T>>,
        rayon::iter::Zip<P, rayon::slice::IterMut<'a, T>>,
    > {
        match self {
            Self::Sequential(items) => Loop::Sequential(items.zip(slice.iter_mut())),
            Self::Parallel(items) => Loop::Parallel(items.zip(slice.par_iter_mut())),
        }
    }

    /// Pair each item with its position.
    pub(crate) fn enumerate(self) -> Loop<std::iter::Enumerate<S>, rayon::iter::Enumerate<P>> {
        match self {
            Self::Sequential(items) => Loop::Sequential(items.enumerate()),
            Self::Parallel(items) => Loop::Parallel(items.enumerate()),
        }
    }

    /// Run `body` on every item.
    pub(crate) fn for_each(self, body: impl Fn(S::Item) + Sync + Send) {
        match self {
            Self::Sequential(items) => items.for_each(body),
            Self::Parallel(items) => items.for_each(body),
        }
    }

    /// Run `body` on every item, lending it scratch state from `init`: one
    /// value for the whole sequential loop, one per Rayon task otherwise.
    pub(crate) fn for_each_init<T>(
        self,
        init: impl Fn() -> T + Sync + Send,
        body: impl Fn(&mut T, S::Item) + Sync + Send,
    ) {
        match self {
            Self::Sequential(items) => {
                let mut state = init();
                items.for_each(|item| body(&mut state, item));
            }
            Self::Parallel(items) => items.for_each_init(init, body),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threads_and_available_ask_for_a_model_owned_pool() {
        assert!(matches!(Parallelism::default(), Parallelism::Sequential));
        assert!(matches!(Parallelism::threads(3), Parallelism::Threads(n) if n.get() == 3));
        assert!(matches!(Parallelism::available(), Parallelism::Threads(_)));
    }

    #[test]
    #[should_panic(expected = "at least one thread")]
    fn a_pool_of_no_threads_is_rejected() {
        let _ = Parallelism::threads(0);
    }

    #[test]
    fn exec_follows_the_calling_thread() {
        assert_eq!(Exec::current(), Exec::Sequential);
        let one = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        assert_eq!(one.install(Exec::current), Exec::Sequential);
        let two = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        assert_eq!(two.install(Exec::current), Exec::Parallel);
    }

    /// Both ways of running a loop see the same items, short tail included.
    #[test]
    fn a_loop_visits_the_same_items_either_way() {
        let visit = |exec: Exec| {
            let mut rows = [0_u32; 7];
            let mut tags = [0_u32; 4];
            let mut seen = [(0_usize, 0_usize); 4];
            exec.chunks_mut(&mut rows, 2)
                .zip_iter_mut(&mut tags)
                .zip_chunks_mut(&mut seen, 1)
                .enumerate()
                .for_each_init(
                    || 10_u32,
                    |base, (i, ((row, tag), seen))| {
                        row.fill(*base + i as u32);
                        *tag = i as u32;
                        seen[0] = (i, row.len());
                    },
                );
            (rows, tags, seen)
        };

        let pool = ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        let sequential = visit(Exec::Sequential);
        assert_eq!(sequential.0, [10, 10, 11, 11, 12, 12, 13]);
        assert_eq!(sequential.1, [0, 1, 2, 3]);
        assert_eq!(sequential.2, [(0, 2), (1, 2), (2, 2), (3, 1)]);
        assert_eq!(pool.install(|| visit(Exec::Parallel)), sequential);
    }
}
