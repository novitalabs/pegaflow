// Copyright 2025 foyer Project Authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Adapted for PegaFlow: simplified to a single-file engine with blocking read/write APIs.

use io_uring::{IoUring, opcode, types::Fd};
use log::{info, warn};
use smallvec::SmallVec;
use std::io;
use std::os::unix::io::RawFd;
use std::sync::mpsc;
use std::thread::JoinHandle;
use tokio::sync::oneshot;

use super::SSD_ALIGNMENT;

const DEFAULT_URING_THREADS: usize = 16;
/// Most iovecs Linux accepts in one vectored request; more fail with `EINVAL`.
const MAX_IOVECS: usize = libc::UIO_MAXIOV as usize;

/// Configuration for io_uring engine.
#[derive(Debug, Clone)]
pub(super) struct UringConfig {
    pub threads: usize,
    pub io_depth: usize,
    /// Enable SQ polling; requires kernel support. Off by default.
    pub sqpoll: bool,
    /// Idle time in ms before the kernel SQ poll thread sleeps.
    pub sqpoll_idle: u32,
}

impl Default for UringConfig {
    fn default() -> Self {
        Self {
            threads: DEFAULT_URING_THREADS,
            io_depth: 128,
            sqpoll: false,
            sqpoll_idle: 10,
        }
    }
}

#[derive(Clone, Copy)]
enum IoType {
    Readv,
    Writev,
}

struct IoCtx {
    io_type: IoType,
    fd: RawFd,
    len: usize,
    offset: u64,
    complete: oneshot::Sender<io::Result<usize>>,
    iovecs: Option<Box<[libc::iovec]>>,
}

// SAFETY: IoCtx is created on one thread and sent to the io_uring shard thread
// via mpsc channel. The raw pointers in iovecs reference pinned memory that
// outlives the I/O operation (guaranteed by the caller).
unsafe impl Send for IoCtx {}

/// A submitted vectored transfer, split into parts of at most [`MAX_IOVECS`].
#[must_use = "the buffers must stay valid until `wait` returns"]
pub(super) struct PendingIo {
    expected: usize,
    parts: SmallVec<[oneshot::Receiver<io::Result<usize>>; 1]>,
}

impl PendingIo {
    /// Wait for the whole transfer. Moving fewer bytes than requested is an error.
    ///
    /// Every part is awaited even after one fails, because the kernel may still
    /// be using the caller's buffers for the others.
    pub(super) async fn wait(self) -> io::Result<()> {
        let mut transferred = 0;
        let mut first_err = None;
        for part in self.parts {
            match part.await {
                Ok(Ok(bytes)) => transferred += bytes,
                Ok(Err(e)) => {
                    first_err.get_or_insert(e);
                }
                Err(_) => {
                    first_err.get_or_insert_with(|| io::Error::other("io_uring shard exited"));
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None if transferred != self.expected => Err(io::Error::other(format!(
                "short transfer: {transferred} of {} bytes",
                self.expected
            ))),
            None => Ok(()),
        }
    }
}

struct UringShard {
    rx: mpsc::Receiver<IoCtx>,
    uring: IoUring,
    io_depth: usize,
}

impl UringShard {
    fn run(mut self) {
        let mut inflight = 0usize;
        let mut channel_closed = false;

        loop {
            // Try to prepare as many as possible up to io_depth.
            while inflight < self.io_depth && !channel_closed {
                let next = if inflight == 0 {
                    // If idle, block until we have at least one ctx.
                    match self.rx.recv() {
                        Ok(ctx) => Some(ctx),
                        Err(e) => {
                            warn!("io_uring shard recv closed: {e}");
                            channel_closed = true;
                            None
                        }
                    }
                } else {
                    match self.rx.try_recv() {
                        Ok(ctx) => Some(ctx),
                        Err(mpsc::TryRecvError::Disconnected) => {
                            channel_closed = true;
                            None
                        }
                        Err(mpsc::TryRecvError::Empty) => None,
                    }
                };
                let ctx = match next {
                    Some(ctx) => ctx,
                    None => break,
                };

                let fd = Fd(ctx.fd);
                let sqe = match ctx.io_type {
                    IoType::Readv => {
                        let iovecs_ptr = ctx
                            .iovecs
                            .as_ref()
                            .expect("readv must have iovecs")
                            .as_ptr();
                        opcode::Readv::new(fd, iovecs_ptr, ctx.len as _)
                            .offset(ctx.offset)
                            .build()
                    }
                    IoType::Writev => {
                        // Safety: iovecs must remain valid until completion
                        let iovecs_ptr = ctx
                            .iovecs
                            .as_ref()
                            .expect("writev must have iovecs")
                            .as_ptr();
                        opcode::Writev::new(fd, iovecs_ptr, ctx.len as _)
                            .offset(ctx.offset)
                            .build()
                    }
                };

                let data = Box::into_raw(Box::new(ctx)) as u64;
                let sqe = sqe.user_data(data);
                // SAFETY: The Box<IoCtx> is leaked via into_raw and recovered in the
                // completion path via Box::from_raw. The iovec pointers within IoCtx
                // reference pinned memory guaranteed by the caller to remain valid
                // until the oneshot completes.
                let push_result = unsafe { self.uring.submission().push(&sqe) };
                if push_result.is_err() {
                    // Recover the leaked IoCtx to avoid memory leak.
                    let ctx = unsafe { Box::from_raw(data as *mut IoCtx) };
                    let _ = ctx
                        .complete
                        .send(Err(io::Error::other("submission queue full")));
                    continue;
                }
                inflight += 1;
            }

            // If channel is closed and no inflight requests, exit gracefully.
            if channel_closed && inflight == 0 {
                info!("io_uring shard shutting down gracefully");
                return;
            }

            if inflight == 0 {
                continue;
            }

            // Submit and wait for at least one completion.
            if let Err(e) = self.uring.submit_and_wait(1) {
                // Fatal error; drop all inflight requests.
                warn!("io_uring submit_and_wait failed: {}, shutting down", e);
                while let Some(cqe) = self.uring.completion().next() {
                    let data = cqe.user_data();
                    if data != 0 {
                        // Safety: data was produced from Box::into_raw.
                        let ctx = unsafe { Box::from_raw(data as *mut IoCtx) };
                        let _ = ctx.complete.send(Err(io::Error::other(format!(
                            "io_uring submit failed: {e}"
                        ))));
                    }
                }
                info!("io_uring shard shut down due to submit error");
                return;
            }

            let mut completed = 0usize;
            for cqe in self.uring.completion() {
                completed += 1;
                let data = cqe.user_data();
                if data == 0 {
                    warn!("io_uring completion with user_data=0, res={}", cqe.result());
                    continue;
                }
                let ctx = unsafe { Box::from_raw(data as *mut IoCtx) };
                let res = cqe.result();
                let send_res = if res < 0 {
                    Err(io::Error::from_raw_os_error(-res))
                } else {
                    Ok(res as usize)
                };
                let _ = ctx.complete.send(send_res);
            }
            inflight = inflight.saturating_sub(completed);
        }
    }
}

/// io_uring based engine for read/write against one or more cache files.
pub(super) struct UringIoEngine {
    fds: Vec<RawFd>,
    txs: Vec<mpsc::SyncSender<IoCtx>>,
    #[allow(
        dead_code,
        reason = "join handles keep io_uring shard threads alive until Drop"
    )]
    handles: Vec<JoinHandle<()>>,
}

impl UringIoEngine {
    pub(super) fn new_multi(fds: Vec<RawFd>, cfg: UringConfig) -> io::Result<Self> {
        if cfg.threads == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "threads must be > 0",
            ));
        }
        if fds.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "at least one fd is required",
            ));
        }

        let mut txs = Vec::with_capacity(cfg.threads);
        let mut handles = Vec::with_capacity(cfg.threads);

        for idx in 0..cfg.threads {
            let (tx, rx) = mpsc::sync_channel(cfg.io_depth * 2);
            let mut builder = IoUring::builder();
            if cfg.sqpoll {
                builder.setup_sqpoll(cfg.sqpoll_idle);
            }
            let uring = builder.build(cfg.io_depth as u32)?;
            let shard = UringShard {
                rx,
                uring,
                io_depth: cfg.io_depth,
            };
            let handle = std::thread::Builder::new()
                .name(format!("pegaflow-uring-{idx}"))
                .spawn(move || shard.run())?;
            txs.push(tx);
            handles.push(handle);
        }

        Ok(Self { fds, txs, handles })
    }

    fn pick_tx(&self, shard_id: usize) -> &mpsc::SyncSender<IoCtx> {
        let idx = if self.txs.len() == 1 {
            0
        } else {
            shard_id % self.txs.len()
        };
        &self.txs[idx]
    }

    fn fd(&self, shard_id: usize) -> io::Result<RawFd> {
        self.fds.get(shard_id).copied().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid SSD shard id {shard_id}"),
            )
        })
    }

    fn validate_direct_io(
        iovecs: impl IntoIterator<Item = (usize, usize)>,
        offset: u64,
    ) -> io::Result<()> {
        Self::ensure_aligned("offset", offset as usize)?;
        for (addr, len) in iovecs {
            Self::ensure_aligned("buffer address", addr)?;
            Self::ensure_aligned("iovec length", len)?;
        }
        Ok(())
    }

    fn ensure_aligned(name: &str, value: usize) -> io::Result<()>
    where
        Self: Sized,
    {
        if value.is_multiple_of(SSD_ALIGNMENT) {
            Ok(())
        } else {
            Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("O_DIRECT {name} {value:#x} is not {SSD_ALIGNMENT}-byte aligned"),
            ))
        }
    }

    /// Read from `offset` into `iovecs` (ptr, len), filling them sequentially.
    ///
    /// # Safety
    /// Caller must ensure all buffer pointers remain valid until [`PendingIo::wait`] returns.
    pub(super) fn readv_at_async(
        &self,
        shard_id: usize,
        iovecs: Vec<(*mut u8, usize)>,
        offset: u64,
    ) -> io::Result<PendingIo> {
        let iovecs = iovecs
            .into_iter()
            .map(|(ptr, len)| libc::iovec {
                iov_base: ptr.cast(),
                iov_len: len,
            })
            .collect();
        self.submit_vectored(IoType::Readv, shard_id, iovecs, offset)
    }

    /// Write `iovecs` (ptr, len) sequentially, starting at `offset`.
    ///
    /// # Safety
    /// Caller must ensure all buffer pointers remain valid until [`PendingIo::wait`] returns.
    pub(super) fn writev_at_async(
        &self,
        shard_id: usize,
        iovecs: Vec<(*const u8, usize)>,
        offset: u64,
    ) -> io::Result<PendingIo> {
        let iovecs = iovecs
            .into_iter()
            .map(|(ptr, len)| libc::iovec {
                iov_base: ptr.cast_mut().cast(),
                iov_len: len,
            })
            .collect();
        self.submit_vectored(IoType::Writev, shard_id, iovecs, offset)
    }

    fn submit_vectored(
        &self,
        io_type: IoType,
        shard_id: usize,
        iovecs: Vec<libc::iovec>,
        offset: u64,
    ) -> io::Result<PendingIo> {
        if iovecs.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "vectored I/O requires at least one iovec",
            ));
        }
        Self::validate_direct_io(
            iovecs.iter().map(|v| (v.iov_base as usize, v.iov_len)),
            offset,
        )?;
        let fd = self.fd(shard_id)?;
        let shard_tx = self.pick_tx(shard_id);

        let mut expected = 0;
        let mut parts = SmallVec::new();
        for chunk in iovecs.chunks(MAX_IOVECS) {
            let (complete, rx) = oneshot::channel();
            parts.push(rx);
            let ctx = IoCtx {
                io_type,
                fd,
                len: chunk.len(),
                offset: offset + expected as u64,
                complete,
                iovecs: Some(chunk.into()),
            };
            expected += chunk.iter().map(|v| v.iov_len).sum::<usize>();

            if let Err(mpsc::SendError(ctx)) = shard_tx.send(ctx) {
                // Report through the receiver instead of returning: earlier parts
                // may be in flight, so the caller still has to wait for them.
                let _ = ctx.complete.send(Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "io_uring shard is not running",
                )));
                break;
            }
        }
        Ok(PendingIo { expected, parts })
    }
}

impl Drop for UringIoEngine {
    fn drop(&mut self) {
        // Drop senders to unblock shards, then join.
        self.txs.clear();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::AsRawFd;

    #[test]
    fn validate_direct_io_rejects_unaligned_offset() {
        let iovecs = vec![(SSD_ALIGNMENT, SSD_ALIGNMENT)];
        let err = UringIoEngine::validate_direct_io(iovecs, 1).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn validate_direct_io_rejects_unaligned_buffer() {
        let iovecs = vec![(SSD_ALIGNMENT + 1, SSD_ALIGNMENT)];
        let err = UringIoEngine::validate_direct_io(iovecs, 0).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn validate_direct_io_rejects_unaligned_length() {
        let iovecs = vec![(SSD_ALIGNMENT, SSD_ALIGNMENT - 1)];
        let err = UringIoEngine::validate_direct_io(iovecs, 0).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    #[derive(Clone)]
    #[repr(align(512))]
    struct Sector([u8; SSD_ALIGNMENT]);

    /// Single-threaded engine, or `None` where io_uring is blocked (e.g. seccomp).
    fn engine(fd: RawFd) -> Option<UringIoEngine> {
        let cfg = UringConfig {
            threads: 1,
            ..UringConfig::default()
        };
        UringIoEngine::new_multi(vec![fd], cfg)
            .inspect_err(|e| eprintln!("Skipping test: io_uring is not available: {e}"))
            .ok()
    }

    #[tokio::test]
    async fn transfers_beyond_the_iovec_limit_round_trip() {
        let file = tempfile::tempfile().unwrap();
        let Some(io) = engine(file.as_raw_fd()) else {
            return;
        };
        let offset = SSD_ALIGNMENT as u64;
        let src: Vec<Sector> = (0..2 * MAX_IOVECS + 1)
            .map(|i| {
                let mut sector = Sector([0; SSD_ALIGNMENT]);
                sector.0[..8].copy_from_slice(&(i as u64 + 1).to_le_bytes());
                sector
            })
            .collect();
        let mut dst = vec![Sector([0; SSD_ALIGNMENT]); src.len()];

        let write = src.iter().map(|s| (s.0.as_ptr(), s.0.len())).collect();
        let write = io.writev_at_async(0, write, offset).unwrap();
        write.wait().await.unwrap();
        let read = dst
            .iter_mut()
            .map(|s| (s.0.as_mut_ptr(), s.0.len()))
            .collect();
        let read = io.readv_at_async(0, read, offset).unwrap();
        read.wait().await.unwrap();

        assert!(src.iter().zip(&dst).all(|(a, b)| a.0 == b.0));
    }

    #[tokio::test]
    async fn short_write_is_an_error() {
        // A non-blocking pipe accepts only what fits its buffer, which gives a
        // deterministic partial write.
        let (_reader, writer) = std::io::pipe().unwrap();
        // SAFETY: `writer` is an open descriptor owned by this test.
        let capacity = unsafe {
            assert_eq!(
                libc::fcntl(writer.as_raw_fd(), libc::F_SETFL, libc::O_NONBLOCK),
                0
            );
            libc::fcntl(writer.as_raw_fd(), libc::F_GETPIPE_SZ)
        };
        let Some(io) = engine(writer.as_raw_fd()) else {
            return;
        };
        let src = vec![Sector([7; SSD_ALIGNMENT]); 2 * capacity as usize / SSD_ALIGNMENT];
        let iovecs = src.iter().map(|s| (s.0.as_ptr(), s.0.len())).collect();
        let write = io.writev_at_async(0, iovecs, 0).unwrap();
        let err = write.wait().await.unwrap_err();
        assert!(err.to_string().contains("short transfer"), "{err}");
    }
}
