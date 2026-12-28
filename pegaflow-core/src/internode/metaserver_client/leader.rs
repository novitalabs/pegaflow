//! Only a successful heartbeat publishes a channel. A standby address is a hint.
use std::sync::{Arc, atomic::Ordering};
use std::time::Duration;

use log::{info, warn};
use pegaflow_common::grpc::{GRPC_CLIENT_HTTP2_KEEPALIVE_INTERVAL, METASERVER_LEADER_HEADER};
use pegaflow_proto::proto::engine::{
    HeartbeatNodeRequest, HeartbeatNodeResponse, meta_server_client::MetaServerClient,
};
use tokio::sync::watch;
use tokio::time::{Instant, sleep, sleep_until, timeout};
use tonic::transport::{Channel, Endpoint};
use tonic::{Code, Status};

use super::{BACKUP_REFILL_MIN_INTERVAL, BackupReporter};
use crate::metrics::core_metrics;

const HEARTBEAT_TIMEOUT: Duration = Duration::from_millis(500);
const WRITE_TIMEOUT: Duration = Duration::from_secs(2);

pub(super) struct Active {
    addr: String,
    pub(super) client: MetaServerClient<Channel>,
}

impl Active {
    fn new(addr: &str) -> Result<Self, Status> {
        let endpoint = Endpoint::from_shared(addr.to_owned())
            .map_err(|_| Status::invalid_argument("invalid MetaServer address"))?;
        if endpoint.uri().scheme_str() != Some("http") || endpoint.uri().host().is_none() {
            return Err(Status::invalid_argument("expected http://host:port"));
        }
        let channel = endpoint
            .connect_timeout(HEARTBEAT_TIMEOUT)
            .http2_keep_alive_interval(GRPC_CLIENT_HTTP2_KEEPALIVE_INTERVAL)
            .keep_alive_while_idle(true)
            .connect_lazy();
        Ok(Self {
            addr: addr.to_owned(),
            client: MetaServerClient::new(channel),
        })
    }

    async fn heartbeat(
        &self,
        request: HeartbeatNodeRequest,
    ) -> Result<HeartbeatNodeResponse, Status> {
        timeout(
            HEARTBEAT_TIMEOUT,
            self.client.clone().heartbeat_node(request),
        )
        .await
        .map_err(|_| Status::deadline_exceeded("heartbeat timed out"))?
        .map(tonic::Response::into_inner)
    }
}

#[derive(Default)]
struct Route {
    active: Option<Arc<Active>>,
    hint: Option<String>,
}

fn redirect(error: &Status) -> Option<String> {
    error
        .metadata()
        .get(METASERVER_LEADER_HEADER)?
        .to_str()
        .ok()
        .map(str::to_owned)
}

#[derive(Clone)]
pub(super) struct LeaderChannel(watch::Sender<Route>);

impl LeaderChannel {
    pub(super) fn new() -> Self {
        Self(watch::channel(Route::default()).0)
    }

    pub(super) fn current(&self) -> Option<Arc<Active>> {
        self.0.borrow().active.clone()
    }

    pub(super) async fn wait(&self) -> Arc<Active> {
        if let Some(active) = self.current() {
            return active;
        }
        let mut changed = self.0.subscribe();
        loop {
            if let Some(active) = changed.borrow_and_update().active.clone() {
                return active;
            }
            // This future holds the sender alive.
            let _ = changed.changed().await;
        }
    }

    // Coalesce failures and ignore late responses from a previous connection.
    fn reset(&self, active: &Arc<Active>, error: &Status) {
        self.0.send_if_modified(|slot| {
            if slot.active.as_ref().is_some_and(|c| Arc::ptr_eq(c, active)) {
                slot.active = None;
                slot.hint = redirect(error);
                return true;
            }
            false
        });
    }

    pub(super) async fn call<T>(
        &self,
        active: &Arc<Active>,
        limit: Duration,
        rpc: impl Future<Output = Result<tonic::Response<T>, Status>>,
    ) -> Result<tonic::Response<T>, Status> {
        let result = timeout(limit, rpc)
            .await
            .unwrap_or_else(|_| Err(Status::deadline_exceeded("MetaServer RPC timed out")));
        if let Err(e) = &result {
            match e.code() {
                Code::FailedPrecondition => {
                    core_metrics().metaserver_session_resets.add(1, &[]);
                    self.reset(active, e);
                }
                Code::Unavailable | Code::DeadlineExceeded | Code::Cancelled | Code::Unknown => {
                    self.reset(active, e);
                }
                _ => {}
            }
        }
        result
    }

    pub(super) async fn write<T, F>(
        &self,
        deadline: Instant,
        request: impl FnOnce(MetaServerClient<Channel>) -> F,
    ) -> Result<tonic::Response<T>, Status>
    where
        F: Future<Output = Result<tonic::Response<T>, Status>>,
    {
        let active = tokio::time::timeout_at(deadline, self.wait())
            .await
            .map_err(|_| Status::unavailable("no MetaServer leader"))?;
        self.call(&active, WRITE_TIMEOUT, request(active.client.clone()))
            .await
    }

    pub(super) async fn run(
        &self,
        seeds: &str,
        node: &str,
        node_id: &str,
        backup: &BackupReporter,
    ) {
        let seeds: Vec<_> = seeds.split(',').map(str::trim).collect();
        let mut index = 0;
        let mut hint: Option<String> = None;
        let mut changed = self.0.subscribe();
        let mut failed = 0usize;
        loop {
            let previous = self.current();
            if previous.is_none() {
                // Consume a redirect once. changed() may already have marked it seen.
                self.0.send_if_modified(|route| {
                    if let Some(next) = route.hint.take() {
                        hint = Some(next);
                    }
                    false
                });
            }
            let redirected = previous.is_none() && hint.is_some();
            let addr: &str = if let Some(current) = &previous {
                &current.addr
            } else if let Some(ref addr) = hint {
                addr
            } else {
                let seed = seeds[index];
                index = (index + 1) % seeds.len();
                seed
            };
            let sent = Instant::now();
            let result = async {
                let active = match &previous {
                    Some(current) => current.clone(),
                    None => Arc::new(Active::new(addr)?),
                };
                let backup_candidates = backup.candidates();
                backup
                    .state
                    .start_report(backup_candidates.iter().map(|g| g.block_hashes.len()).sum());
                let response = active
                    .heartbeat(HeartbeatNodeRequest {
                        node: node.to_owned(),
                        node_id: node_id.to_owned(),
                        has_instance: backup.state.has_instance.load(Ordering::Relaxed),
                        backup_candidates,
                    })
                    .await?;
                Ok::<_, Status>((active, response))
            }
            .await;
            match result {
                Ok((active, response)) => {
                    hint = None;
                    failed = 0;
                    if previous.is_none() {
                        info!(
                            "MetaServer heartbeat established at {} for {node_id}",
                            active.addr
                        );
                        self.0.send_replace(Route {
                            active: Some(active),
                            hint: None,
                        });
                    }
                    if changed.borrow_and_update().active.is_none() {
                        continue;
                    }
                    backup.apply(&response);
                    let due = Instant::now()
                        + Duration::from_secs((response.stale_after_secs / 2).max(1));
                    tokio::select! {
                        _ = changed.changed() => {},
                        _ = sleep_until(due) => {},
                        _ = backup.state.refill.notified() => {
                            tokio::select! {
                                _ = changed.changed() => {},
                                _ = sleep_until(sent + BACKUP_REFILL_MIN_INTERVAL) => {},
                            }
                        }
                    }
                }
                Err(err) => {
                    core_metrics().metaserver_heartbeat_failures.add(1, &[]);
                    if failed == 0 {
                        warn!("MetaServer heartbeat failed at {addr}: {err}");
                    }
                    if let Some(active) = &previous {
                        self.reset(active, &err);
                        continue;
                    }
                    // Follow at most one redirect per seed, even when hints are stale.
                    hint = if redirected {
                        None
                    } else {
                        redirect(&err).filter(|uri| uri != addr)
                    };
                    if hint.is_none() {
                        failed += 1;
                        if failed.is_multiple_of(seeds.len()) {
                            let ms = 100u64 << (failed / seeds.len() - 1).min(3);
                            sleep(Duration::from_millis(ms + rand::random_range(0..50))).await;
                        }
                    }
                }
            }
        }
    }
}
