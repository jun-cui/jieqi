//! A value that several processes can share, so that engines which play with the same network keep
//! one copy of it between them. A processor caches a page of memory once, however many processes
//! read it: eight engines at a time search faster with one network than with eight copies of it.
//!
//! Only Windows shares so far; elsewhere every process keeps a copy of its own.

use std::alloc::{Layout, alloc_zeroed, handle_alloc_error};
use std::ops::Deref;

/// Types that are nothing but numbers in a fixed order.
///
/// # Safety
///
/// Any bytes must make a valid value, the type must have a size, and its layout must be the same
/// in every program (`repr(C)`).
pub unsafe trait Plain: PartialEq + Send + Sync {}

/// A value that is all zeros, made on the heap.
pub fn zeroed<T: Plain>() -> Box<T> {
    let layout = Layout::new::<T>();
    // SAFETY: the layout is that of `T`, which has a size, and zeros make a valid `T`. The box
    // frees the memory with the same layout.
    unsafe {
        let start = alloc_zeroed(layout);
        if start.is_null() {
            handle_alloc_error(layout);
        }
        Box::from_raw(start.cast())
    }
}

/// A value on the heap, in memory of this process or in memory it shares with others.
pub struct Memory<T: Plain>(Home<T>);

enum Home<T: Plain> {
    Own(Box<T>),
    #[cfg(windows)]
    Shared(section::Section<T>),
}

impl<T: Plain> Memory<T> {
    /// The value in memory of this process.
    pub fn new(value: Box<T>) -> Memory<T> {
        Memory(Home::Own(value))
    }

    /// The same value, in one place for all processes that share it under this `name`. Where the
    /// system shares nothing, or another value has the name, it stays where it is.
    pub fn shared(self, name: &str) -> Memory<T> {
        #[cfg(windows)]
        if let Some(section) = section::Section::open(name, &*self) {
            return Memory(Home::Shared(section));
        }
        let _ = name;
        self
    }

    /// Whether other processes can share the value.
    #[cfg(test)]
    fn is_shared(&self) -> bool {
        !matches!(self.0, Home::Own(_))
    }
}

impl<T: Plain> Deref for Memory<T> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &T {
        match &self.0 {
            Home::Own(value) => value,
            #[cfg(windows)]
            Home::Shared(section) => section.value(),
        }
    }
}

/// Memory with a name, which Windows keeps for as long as a process holds it.
#[cfg(windows)]
mod section {
    use std::ffi::c_void;
    use std::io::Error;
    use std::marker::PhantomData;
    use std::ptr::null;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::time::Duration;

    use super::Plain;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileMappingW(
            file: *mut c_void,
            security: *const c_void,
            protection: u32,
            size_high: u32,
            size_low: u32,
            name: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(
            section: *mut c_void,
            access: u32,
            offset_high: u32,
            offset_low: u32,
            size: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(view: *const c_void) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    const NO_FILE: *mut c_void = -1isize as *mut c_void;
    const PAGE_READWRITE: u32 = 4;
    const FILE_MAP_WRITE: u32 = 2;
    const FILE_MAP_READ: u32 = 4;
    const ERROR_ALREADY_EXISTS: i32 = 183;

    /// What the memory holds.
    #[repr(C)]
    struct Content<T> {
        /// [`READY`] once the value is there.
        state: AtomicU32,
        value: T,
    }

    const READY: u32 = 1;

    /// A view of such memory, which only reads it, and the handle that keeps its name.
    pub(super) struct Section<T> {
        view: *const c_void,
        handle: *mut c_void,
        content: PhantomData<Content<T>>,
    }

    // SAFETY: the view is only read, and handles belong to the whole process.
    unsafe impl<T: Plain> Send for Section<T> {}
    // SAFETY: as above.
    unsafe impl<T: Plain> Sync for Section<T> {}

    impl<T: Plain> Section<T> {
        /// The memory with this name if it holds `value`, or new memory that does.
        pub(super) fn open(name: &str, value: &T) -> Option<Section<T>> {
            let name: Vec<u16> = format!("Local\\{name}\0").encode_utf16().collect();
            let size = size_of::<Content<T>>();
            // SAFETY: the name ends with a zero and outlives the call; the function allows calls
            // without a file and without security attributes.
            let handle = unsafe {
                CreateFileMappingW(
                    NO_FILE,
                    null(),
                    PAGE_READWRITE,
                    (size as u64 >> 32) as u32,
                    size as u32,
                    name.as_ptr(),
                )
            };
            let found = Error::last_os_error().raw_os_error() == Some(ERROR_ALREADY_EXISTS);
            if handle.is_null() {
                return None;
            }
            // From here on, dropping the section lets go of the handle and the view.
            let mut section = Section { view: null(), handle, content: PhantomData };
            if !found {
                section.write(value)?;
            }
            // SAFETY: the handle is open. There is no view of this size where the memory with the
            // name is smaller.
            section.view = unsafe { MapViewOfFile(handle, FILE_MAP_READ, 0, 0, size) };
            let there = !section.view.is_null() && section.is_ready();
            (there && section.value() == value).then_some(section)
        }

        /// Writes the value into new memory, and then that it is there.
        fn write(&self, value: &T) -> Option<()> {
            // SAFETY: the handle is open, and its memory as large as the content.
            let view = unsafe {
                MapViewOfFile(self.handle, FILE_MAP_WRITE, 0, 0, size_of::<Content<T>>())
            };
            if view.is_null() {
                return None;
            }
            let content = view.cast::<Content<T>>();
            // SAFETY: the view has room for the content and is aligned to 64 KiB. Nobody reads the
            // value before the state says so, and nobody else writes it.
            unsafe {
                (&raw mut (*content).value).copy_from_nonoverlapping(value, 1);
                (*content).state.store(READY, Ordering::Release);
                UnmapViewOfFile(view);
            }
            Some(())
        }

        /// Whether the value is there; waits up to a second for the process that writes it.
        fn is_ready(&self) -> bool {
            // SAFETY: the view is open and starts with the state, which is only used as an atomic.
            let state = unsafe { &(*self.view.cast::<Content<T>>()).state };
            (0..1000).any(|tries| {
                if tries > 0 {
                    std::thread::sleep(Duration::from_millis(1));
                }
                state.load(Ordering::Acquire) == READY
            })
        }

        #[inline(always)]
        pub(super) fn value(&self) -> &T {
            // SAFETY: `open` gives out no section without a view, and none whose value is not
            // there. Nobody writes to it after that, and any bytes are a valid `T`.
            unsafe { &(*self.view.cast::<Content<T>>()).value }
        }
    }

    impl<T> Drop for Section<T> {
        fn drop(&mut self) {
            // SAFETY: `open` opened both, and nothing uses them after this.
            unsafe {
                if !self.view.is_null() {
                    UnmapViewOfFile(self.view);
                }
                CloseHandle(self.handle);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(PartialEq)]
    #[repr(C, align(64))]
    struct Numbers([i16; 100_000]);

    // SAFETY: an array of integers, in the order C keeps it.
    unsafe impl Plain for Numbers {}

    #[test]
    fn equal_values_share_a_place() {
        let name = format!("jieqi-memory-test-{}", std::process::id());
        let numbers = |step: i16| {
            let mut numbers = zeroed::<Numbers>();
            numbers.0.iter_mut().enumerate().for_each(|(i, v)| *v = (i % 251) as i16 * step);
            Memory::new(numbers)
        };
        let own = numbers(1);
        let (first, second) = (numbers(1).shared(&name), numbers(1).shared(&name));
        assert!(!own.is_shared());
        assert_eq!((first.is_shared(), second.is_shared()), (cfg!(windows), cfg!(windows)));
        assert!(*own == *first && *own == *second);
        assert!(std::ptr::from_ref(&*first).is_aligned());
        // Another value with the same name stays on its own.
        let other = numbers(2).shared(&name);
        assert!(!other.is_shared() && *other == *numbers(2));
        // The name is free again once nobody holds it.
        drop((first, second));
        let other = numbers(2).shared(&name);
        assert_eq!(other.is_shared(), cfg!(windows));
        assert!(*other == *numbers(2));
    }
}
