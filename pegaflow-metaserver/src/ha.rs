//! A lease owns one submission queue. Never transfer queued RPCs to a new term.
mod oplog;
mod snapshot;

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use log::{error, info, warn};
use redis::aio::MultiplexedConnection;
use tokio::sync::{mpsc, oneshot, watch};
use tonic::Status;
use uuid::Uuid;

use self::oplog::{Cursor, RedisLog, TTL};
use crate::backup::BackupPlanner;
use crate::metric::REPLICATION;
use crate::store::command::{Command, Reply};
use crate::store::{BlockHashStore, Change, StoreError, monotonic_now};

const BATCH_BYTES: usize = 2 * 1024 * 1024;
const LOCAL_LEASE: Duration = TTL.saturating_sub(Duration::from_millis(300));
type Response = oneshot::Sender<Result<Reply, Status>>;
type Submission = (Change, Response);

struct Committed {
    cursor: Cursor,
    commands: Vec<Command>,
    replies: Vec<Response>,
}

impl Committed {
    fn apply(self, store: &BlockHashStore) -> Cursor {
        for (cmd, reply) in self.commands.into_iter().zip(self.replies) {
            let _ = reply.send(store.apply(cmd).map_err(Status::from));
        }
        REPLICATION.applied.record(self.cursor.seq, &[]);
        self.cursor
    }
}

struct Leader {
    deadline: Duration,
    queue: mpsc::Sender<Submission>,
    backup: Option<Arc<BackupPlanner>>,
}

impl Leader {
    fn new(
        deadline: Duration,
        queue: mpsc::Sender<Submission>,
        backup_delay: Option<Duration>,
    ) -> Self {
        Self {
            deadline,
            queue,
            backup: backup_delay.map(|delay| Arc::new(BackupPlanner::new(delay))),
        }
    }
}

enum Role {
    Standby,
    Primary(Leader),
}

#[derive(Clone)]
enum Mode {
    Standalone(Option<Arc<BackupPlanner>>),
    Replicated(watch::Receiver<Role>),
}

#[derive(Clone)]
pub(crate) struct Metadata {
    pub(crate) store: Arc<BlockHashStore>,
    mode: Mode,
    pub(crate) shutdown: watch::Sender<bool>,
}

fn unavailable() -> Status {
    Status::unavailable("MetaServer has no active local lease")
}

impl From<StoreError> for Status {
    fn from(err: StoreError) -> Self {
        match err {
            StoreError::UnknownNode => Status::failed_precondition("unknown node"),
            StoreError::StaleSession => Status::failed_precondition("stale node session"),
            StoreError::SupersededWrite => Status::aborted("write superseded by a newer sequence"),
        }
    }
}

impl Metadata {
    pub(crate) fn standalone(store: Arc<BlockHashStore>, backup_delay: Option<Duration>) -> Self {
        Self {
            store,
            mode: Mode::Standalone(backup_delay.map(|delay| Arc::new(BackupPlanner::new(delay)))),
            shutdown: watch::channel(false).0,
        }
    }

    pub(crate) async fn open(
        store: Arc<BlockHashStore>,
        url: &str,
        cluster: &str,
        addr: SocketAddr,
        backup_delay: Option<Duration>,
    ) -> Result<(Self, tokio::task::JoinHandle<()>)> {
        ensure!(
            !addr.ip().is_unspecified() && addr.port() != 0,
            "HA requires a reachable --addr with a concrete IP and nonzero port"
        );
        let advertise = format!("http://{addr}");
        let log = RedisLog::open(url, cluster, store.config(), 256 << 20).await?;
        let (tx, rx) = watch::channel(Role::Standby);
        let (shutdown, stop) = watch::channel(false);
        let replica = store.clone();
        let state = Replica {
            role: tx,
            stop,
            backup_delay,
        };
        let task = tokio::spawn(async move {
            if let Err(e) = replicate(log, replica, state, advertise).await {
                error!("Replication stopped: {e:#}");
            }
        });
        let meta = Self {
            store,
            mode: Mode::Replicated(rx),
            shutdown,
        };
        Ok((meta, task))
    }

    // Capture the submission queue and the backup planner from the same term.
    pub(crate) fn access(&self) -> Result<Access<'_>, Status> {
        let (queue, backup) = match &self.mode {
            Mode::Standalone(planner) => (None, planner.clone()),
            Mode::Replicated(state) => match &*state.borrow() {
                Role::Primary(l) if monotonic_now() < l.deadline && !l.queue.is_closed() => {
                    (Some(l.queue.clone()), l.backup.clone())
                }
                _ => return Err(unavailable()),
            },
        };
        Ok(Access {
            meta: self,
            queue,
            backup,
        })
    }

    pub(crate) fn healthy(&self) -> bool {
        match &self.mode {
            Mode::Standalone(_) => true,
            Mode::Replicated(state) => state.has_changed().is_ok(),
        }
    }

    pub(crate) fn ready(&self) -> bool {
        self.access().is_ok()
    }

    pub(crate) fn read<T>(
        &self,
        f: impl FnOnce(Option<&BackupPlanner>) -> Result<T, Status>,
    ) -> Result<T, Status> {
        self.access()?.read(f)
    }

    pub(crate) async fn submit(&self, change: Change) -> Result<Reply, Status> {
        self.access()?.submit(change).await
    }
}

pub(crate) struct Access<'a> {
    meta: &'a Metadata,
    queue: Option<mpsc::Sender<Submission>>,
    backup: Option<Arc<BackupPlanner>>,
}

impl Access<'_> {
    // A long lookup must not return a previous term's answer after a pause.
    pub(crate) fn read<T>(
        &self,
        f: impl FnOnce(Option<&BackupPlanner>) -> Result<T, Status>,
    ) -> Result<T, Status> {
        let reply = f(self.backup.as_deref())?;
        self.check_term()?;
        Ok(reply)
    }

    fn check_term(&self) -> Result<(), Status> {
        if let Some(queue) = &self.queue
            && !self
                .meta
                .access()?
                .queue
                .is_some_and(|current| current.same_channel(queue))
        {
            return Err(unavailable());
        }
        Ok(())
    }

    pub(crate) async fn submit(&self, change: Change) -> Result<Reply, Status> {
        if let Some(queue) = &self.queue {
            if matches!(
                change,
                Change::Insert { sequence: 0, .. } | Change::Remove { sequence: 0, .. }
            ) {
                return Err(Status::invalid_argument(
                    "HA writes require a positive sequence",
                ));
            }
            let (tx, rx) = oneshot::channel();
            queue.try_send((change, tx)).map_err(|e| match e {
                mpsc::error::TrySendError::Full(_) => {
                    Status::resource_exhausted("MetaServer queue full")
                }
                mpsc::error::TrySendError::Closed(_) => unavailable(),
            })?;
            let result = rx.await.map_err(|_| unavailable())?;
            self.check_term()?;
            return result;
        }
        if matches!(
            change,
            Change::Unregister { .. } | Change::Sweep | Change::Cleanup | Change::Clear
        ) {
            let store = self.meta.store.clone();
            return Ok(tokio::task::spawn_blocking(move || store.submit(change))
                .await
                .map_err(|e| Status::internal(format!("metadata worker failed: {e}")))??);
        }
        Ok(self.meta.store.submit(change)?)
    }
}

struct Replica {
    role: watch::Sender<Role>,
    stop: watch::Receiver<bool>,
    backup_delay: Option<Duration>,
}

impl Replica {
    fn stopping(&self) -> bool {
        *self.stop.borrow() || self.role.is_closed()
    }
}

async fn replicate(
    log: RedisLog,
    store: Arc<BlockHashStore>,
    mut state: Replica,
    advertise: String,
) -> Result<()> {
    let mut applied = log.start();
    REPLICATION.applied.record(applied.seq, &[]);
    while !state.stopping() {
        let result = follow(&log, &store, &mut state, &mut applied, &advertise).await;
        state.role.send_replace(Role::Standby);
        if let Err(e) = result {
            // Never resume from a cursor that may cover a partial apply.
            if e.is::<tokio::task::JoinError>() {
                return Err(e);
            }
            warn!("HA replica unavailable at {}: {e:#}", applied.seq);
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    }
    Ok(())
}

async fn follow(
    log: &RedisLog,
    store: &Arc<BlockHashStore>,
    state: &mut Replica,
    applied: &mut Cursor,
    advertise: &str,
) -> Result<()> {
    let mut conn = log.connect().await?;
    let token = Uuid::new_v4().to_string();
    let mut builder = snapshot::Builder::default();
    while !state.stopping() {
        let sent = monotonic_now();
        let oplog::Progress {
            owner,
            floor,
            snapshot,
        } = log.acquire(&mut conn, &token, applied, advertise).await?;
        if owner == token {
            let result = lead(log, &mut conn, store, state, applied, &token, sent).await;
            // Stop serving before releasing. A delayed release cannot delete another term.
            if let Err(e) = log.release(&mut conn, &token).await {
                warn!("HA lease release failed: {e}");
            }
            return result;
        }
        if applied.seq > 1 && !applied.can_replay(floor) {
            // This cursor can no longer replay. Free the old index before
            // allocating its replacement and stay unpromotable on failure.
            let stale = store.clone();
            tokio::task::spawn_blocking(move || stale.discard_stale_index()).await??;
            *applied = log.start();
            REPLICATION.applied.record(applied.seq, &[]);
        }
        if applied.seq == 1 && (snapshot > 1 || floor > 1) {
            // A cold restore may fetch thousands of chunks. Drop the private
            // image on shutdown instead of waiting for all of those reads.
            *applied = tokio::select! {
                _ = state.stop.changed() => return Ok(()),
                cursor = snapshot::restore(log, &mut conn, store, floor) => cursor?,
            };
            REPLICATION.applied.record(applied.seq, &[]);
            if applied.seq > 1 {
                continue;
            }
        }
        let replay = async {
            if let Err(e) = builder.tick(log, &mut conn, store, &owner, applied).await {
                warn!("HA snapshot failed: {e:#}");
            }
            log.read(&conn, applied).await
        };
        let batches = tokio::select! {
            biased;
            _ = state.stop.changed() => return Ok(()),
            result = replay => result?,
        };
        if !batches.is_empty() {
            let store = store.clone();
            let mut cursor = applied.clone();
            *applied = tokio::task::spawn_blocking(move || {
                for (next, commands) in batches {
                    for command in commands {
                        // Deterministic domain rejections are part of the history.
                        let _ = store.apply(command);
                    }
                    cursor = next;
                    REPLICATION.applied.record(cursor.seq, &[]);
                }
                cursor
            })
            .await?;
        }
    }
    Ok(())
}

async fn lead(
    log: &RedisLog,
    control: &mut MultiplexedConnection,
    store: &Arc<BlockHashStore>,
    state: &mut Replica,
    applied: &mut Cursor,
    token: &str,
    acquired: Duration,
) -> Result<()> {
    let deadline = acquired + LOCAL_LEASE;
    let writer = log.connect().await?;
    ensure!(
        !state.stopping() && monotonic_now() < deadline,
        "lease no longer needed or expired during acquisition"
    );
    let (queue, requests) = mpsc::channel(128);
    let (committed, rx) = mpsc::channel(1);
    let replica = store.clone();
    let cursor = applied.clone();
    let apply = tokio::task::spawn_blocking(move || apply_loop(replica, rx, cursor));
    state.role.send_replace(Role::Primary(Leader::new(
        deadline,
        queue,
        state.backup_delay,
    )));
    info!("HA leader ready at batch {}", applied.seq);
    let result = tokio::select! {
        _ = state.stop.changed() => Ok(()),
        result = commit_loop(log, writer, token, applied.clone(), requests, committed) => result,
        result = async {
            let mut last_sent = acquired;
            loop {
                // Connection setup and Redis latency consume the current lease.
                let due = last_sent + TTL / 3;
                tokio::time::sleep(due.saturating_sub(monotonic_now())).await;
                let until = last_sent + LOCAL_LEASE;
                let sent = monotonic_now();
                ensure!(sent < until, "local lease expired");
                log.renew(control, token).await?;
                ensure!(monotonic_now() < until, "late lease renewal");
                last_sent = sent;
                state.role.send_modify(|l| {
                    if let Role::Primary(leader) = l { leader.deadline = sent + LOCAL_LEASE; }
                });
            }
        } => result,
    };
    state.role.send_replace(Role::Standby);
    // Cancelling the commit future closes the channel. Drain confirmed work,
    // then XREAD from the applied cursor, including any ambiguous last append.
    *applied = apply.await?;
    result
}

fn command_bytes(change: &Change) -> usize {
    size_of::<Command>()
        + match change {
            Change::Insert {
                namespace,
                node,
                hashes,
                ..
            }
            | Change::Remove {
                namespace,
                node,
                hashes,
                ..
            } => {
                namespace.len()
                    + node.len()
                    + size_of_val(hashes.as_slice())
                    + hashes.iter().map(Vec::len).sum::<usize>()
            }
            Change::Heartbeat { node, .. } | Change::Unregister { node, .. } => node.len(),
            Change::Sweep | Change::Cleanup | Change::Clear => 0,
        }
}

// Take only the ready prefix that fits. Keep at most one request outside the
// queue for the next batch, and never split a single oversized RPC.
async fn next_batch(
    requests: &mut mpsc::Receiver<Submission>,
    pending: &mut Option<Submission>,
) -> Option<(Vec<Command>, Vec<Response>)> {
    let first = match pending.take() {
        Some(item) => item,
        None => requests.recv().await?,
    };
    let ready = requests.len().min(requests.max_capacity() - 1);
    let mut commands = Vec::with_capacity(ready + 1);
    let mut replies = Vec::with_capacity(ready + 1);
    let mut bytes = 0;
    let rest = std::iter::from_fn(|| requests.try_recv().ok()).take(ready);
    for (change, reply) in std::iter::once(first).chain(rest) {
        bytes += command_bytes(&change);
        if bytes > BATCH_BYTES && !commands.is_empty() {
            *pending = Some((change, reply));
            break;
        }
        commands.push(Command::new(change));
        replies.push(reply);
    }
    Some((commands, replies))
}

async fn commit_loop(
    log: &RedisLog,
    mut conn: MultiplexedConnection,
    token: &str,
    mut cursor: Cursor,
    mut requests: mpsc::Receiver<Submission>,
    committed: mpsc::Sender<Committed>,
) -> Result<()> {
    let mut pending = None;
    loop {
        // Reserve before appending so Redis can be at most one batch ahead of apply.
        let slot = committed.reserve().await.context("apply worker stopped")?;
        let Some((commands, replies)) = next_batch(&mut requests, &mut pending).await else {
            return Ok(());
        };
        let next = cursor.next();
        let start = Instant::now();
        if !log
            .append(&mut conn, token, &cursor, &next, &commands)
            .await?
        {
            for reply in replies {
                let _ = reply.send(Err(Status::resource_exhausted("HA log budget exhausted")));
            }
            continue;
        }
        REPLICATION.batch_size.record(commands.len() as u64, &[]);
        REPLICATION
            .append_time
            .record(start.elapsed().as_secs_f64(), &[]);
        cursor = next;
        slot.send(Committed {
            cursor: cursor.clone(),
            commands,
            replies,
        });
    }
}

fn apply_loop(
    store: Arc<BlockHashStore>,
    mut rx: mpsc::Receiver<Committed>,
    mut cursor: Cursor,
) -> Cursor {
    while let Some(batch) = rx.blocking_recv() {
        cursor = batch.apply(&store);
    }
    cursor
}

#[cfg(test)]
mod tests;
