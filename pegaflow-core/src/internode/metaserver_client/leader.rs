//! A single heartbeat task discovers and validates the active channel.
use std::error::Error;
use std::sync::{Arc, atomic::Ordering};
use std::time::Duration;

use log::{info, warn};
use pegaflow_common::grpc::{GRPC_CLIENT_HTTP2_KEEPALIVE_INTERVAL, metaserver_leader_key};
use pegaflow_proto::proto::engine::{
    HeartbeatNodeRequest, HeartbeatNodeResponse, meta_server_client::MetaServerClient,
};
use tokio::sync::{Notify, watch};
use tokio::time::{Instant, sleep, sleep_until, timeout};
use tonic::transport::{Channel, Endpoint};
use tonic::{Code, Status};

use super::{BackupReporter, UNREGISTER_TIMEOUT_SECS, UnregisterNodeRequest};
use crate::metrics::core_metrics;

const HEARTBEAT_TIMEOUT: Duration = Duration::from_millis(500);
const MIN_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(1);
const WRITE_TIMEOUT: Duration = Duration::from_secs(2);

pub(super) enum Rpc {
    #[cfg(feature = "rdma")]
    Read(Duration),
    Write(Duration),
    StandaloneWrite,
}

pub(super) struct Active {
    pub(super) addr: String,
    can_fail_over: bool,
    probe: Notify,
    pub(super) client: MetaServerClient<Channel>,
}

fn transport_failure(status: &Status) -> bool {
    match status.code() {
        Code::Unavailable | Code::DeadlineExceeded | Code::Cancelled | Code::Unknown => true,
        // Tonic also maps HTTP/2 stream resets to INTERNAL. A server-sent
        // application status has no local HTTP/2 error in its source chain.
        Code::Internal => std::iter::successors(status.source(), |&cause| cause.source())
            .any(|cause| cause.is::<h2::Error>()),
        _ => false,
    }
}

impl Active {
    fn new(addr: &str, can_fail_over: bool) -> Result<Self, Status> {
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
            can_fail_over,
            probe: Notify::new(),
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

#[derive(Clone)]
pub enum MetaServerDiscovery {
    Static(String),
    Redis { client: redis::Client, key: String },
}

impl From<String> for MetaServerDiscovery {
    fn from(addr: String) -> Self {
        Self::Static(addr)
    }
}

impl MetaServerDiscovery {
    pub fn redis(url: &str, cluster: &str) -> Result<Self, &'static str> {
        let key = metaserver_leader_key(cluster)?;
        let client = redis::Client::open(url).map_err(|_| "invalid MetaServer Redis endpoint")?;
        if matches!(
            client.get_connection_info().addr,
            redis::ConnectionAddr::TcpTls { .. }
        ) {
            let _ = rustls::crypto::ring::default_provider().install_default();
        }
        Ok(Self::Redis { client, key })
    }

    async fn resolve(&self) -> Result<String, Status> {
        match self {
            Self::Static(addr) => Ok(addr.clone()),
            Self::Redis { client, key } => {
                let lookup = async {
                    let mut conn = client.get_multiplexed_async_connection().await?;
                    redis::cmd("GET")
                        .arg(key)
                        .query_async::<Option<String>>(&mut conn)
                        .await
                };
                timeout(HEARTBEAT_TIMEOUT, lookup)
                    .await
                    .map_err(|_| Status::deadline_exceeded("leader lookup timed out"))?
                    .map_err(|_| Status::unavailable("Redis leader lookup failed"))?
                    .ok_or_else(|| Status::unavailable("no MetaServer leader"))
            }
        }
    }

    pub(super) async fn unregister(
        &self,
        last: &Active,
        request: UnregisterNodeRequest,
    ) -> Result<(), Status> {
        // A quiet client can miss a promotion between heartbeats. Fall back
        // to the last channel when Redis is unavailable during shutdown.
        timeout(Duration::from_secs(UNREGISTER_TIMEOUT_SECS), async {
            let mut client = last.client.clone();
            if last.can_fail_over
                && let Ok(addr) = self.resolve().await
                && addr != last.addr
            {
                client = Active::new(&addr, true)?.client;
            }
            client.unregister_node(request).await
        })
        .await
        .map_err(|_| Status::deadline_exceeded("MetaServer unregister timed out"))??;
        Ok(())
    }
}

enum Connection {
    Connecting,
    Ready(Arc<Active>),
    StandaloneBackoff,
}

impl Connection {
    fn active(&self) -> Option<&Arc<Active>> {
        match self {
            Self::Ready(active) => Some(active),
            _ => None,
        }
    }
}

#[derive(Clone)]
pub(super) struct LeaderChannel(watch::Sender<Connection>);

impl LeaderChannel {
    pub(super) fn new() -> Self {
        Self(watch::channel(Connection::Connecting).0)
    }

    pub(super) fn current(&self) -> Option<Arc<Active>> {
        self.0.borrow().active().cloned()
    }

    // Wait for initial registration or HA discovery. A failed static endpoint
    // has no other candidate, so let this drain finish during reconnect backoff.
    async fn writable(&self, deadline: Instant) -> Option<Arc<Active>> {
        if let Some(active) = self.current() {
            return Some(active);
        }
        let mut changed = self.0.subscribe();
        let ready = changed.wait_for(|s| !matches!(s, Connection::Connecting));
        tokio::time::timeout_at(deadline, ready)
            .await
            .ok()?
            .ok()?
            .active()
            .cloned()
    }

    #[cfg(all(test, feature = "rdma"))]
    pub(super) async fn wait(&self) -> Arc<Active> {
        self.0
            .subscribe()
            .wait_for(|s| s.active().is_some())
            .await
            .unwrap()
            .active()
            .unwrap()
            .clone()
    }

    // Coalesce failures and ignore late responses from a previous connection.
    fn reset(&self, active: &Arc<Active>) {
        self.0.send_if_modified(|slot| {
            if slot.active().is_some_and(|c| Arc::ptr_eq(c, active)) {
                *slot = if active.can_fail_over {
                    Connection::Connecting
                } else {
                    Connection::StandaloneBackoff
                };
                return true;
            }
            false
        });
    }

    pub(super) async fn call<T>(
        &self,
        active: &Arc<Active>,
        kind: Rpc,
        rpc: impl Future<Output = Result<tonic::Response<T>, Status>>,
    ) -> Result<tonic::Response<T>, Status> {
        let (limit, read) = match kind {
            #[cfg(feature = "rdma")]
            Rpc::Read(limit) => (Some(limit), true),
            Rpc::Write(limit) => (Some(limit), false),
            Rpc::StandaloneWrite => (None, false),
        };
        let result = match limit {
            Some(limit) => timeout(limit, rpc)
                .await
                .unwrap_or_else(|_| Err(Status::deadline_exceeded("MetaServer RPC timed out"))),
            None => rpc.await,
        };
        if let Err(e) = &result {
            match e.code() {
                Code::FailedPrecondition => {
                    core_metrics().metaserver_session_resets.add(1, &[]);
                    self.reset(active);
                }
                code if transport_failure(e) => {
                    // Slow reads leave the channel usable until a heartbeat confirms failure.
                    if read && !matches!(code, Code::Unavailable | Code::Internal) {
                        active.probe.notify_one();
                    } else {
                        self.reset(active);
                    }
                }
                _ => {}
            }
        }
        result
    }

    pub(super) async fn write<T, F>(
        &self,
        deadline: Instant,
        request: impl Fn(MetaServerClient<Channel>) -> F,
    ) -> Result<tonic::Response<T>, Status>
    where
        F: Future<Output = Result<tonic::Response<T>, Status>>,
    {
        let active = self
            .writable(deadline)
            .await
            .ok_or_else(|| Status::unavailable("no MetaServer leader"))?;
        // A direct server has no term fence. A locally cancelled insert could
        // finish after a later remove, so keep the sender ordered until reply.
        if !active.can_fail_over {
            return self
                .call(
                    &active,
                    Rpc::StandaloneWrite,
                    request(active.client.clone()),
                )
                .await;
        }
        // Both attempts share the drain deadline. Limit the first attempt
        // separately so a stuck primary leaves time to discover its successor.
        let send = async |active: &Arc<Active>| {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(Status::deadline_exceeded("MetaServer drain timed out"));
            }
            self.call(
                active,
                Rpc::Write(remaining.min(WRITE_TIMEOUT)),
                request(active.client.clone()),
            )
            .await
        };
        let result = send(&active).await;
        if let Err(error) = &result
            && transport_failure(error)
            && Instant::now() < deadline
            && let Some(next) = self.writable(deadline).await
            && next.addr != active.addr
        {
            return send(&next).await;
        }
        result
    }

    pub(super) async fn run(
        &self,
        discovery: &MetaServerDiscovery,
        node: &str,
        node_id: &str,
        backup: &BackupReporter,
        shutdown: &Notify,
    ) -> Option<Arc<Active>> {
        // A lost heartbeat reply can still leave a live session on the server.
        // Keep its channel for unregister only, even if discovery invalidates it.
        let mut last_heartbeat = None;
        let mut changed = self.0.subscribe();
        let mut failed = 0usize;
        loop {
            let previous = self.current();
            let sent = Instant::now();
            // Stop before the next heartbeat, never in the middle of one. A
            // cancelled heartbeat could otherwise re-register after shutdown.
            let connect = async {
                match &previous {
                    Some(current) => Ok(current.clone()),
                    None => Active::new(
                        &discovery.resolve().await?,
                        matches!(discovery, MetaServerDiscovery::Redis { .. }),
                    )
                    .map(Arc::new),
                }
            };
            let active = tokio::select! {
                biased;
                _ = shutdown.notified() => return last_heartbeat,
                result = connect => result,
            };
            let result = async {
                let active = active?;
                last_heartbeat = Some(active.clone());
                // Discovery must work even when processing a candidate report
                // consistently exceeds the heartbeat deadline.
                let backup_candidates = if previous.is_some() {
                    backup.candidates(node, node_id)
                } else {
                    Vec::new()
                };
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
                    failed = 0;
                    if previous.is_none() {
                        info!(
                            "MetaServer heartbeat established at {} for {node_id}",
                            active.addr
                        );
                        self.0.send_replace(Connection::Ready(active.clone()));
                    }
                    if changed.borrow_and_update().active().is_none() {
                        continue;
                    }
                    backup.apply(&response);
                    let due = Instant::now()
                        + Duration::from_secs((response.stale_after_secs / 2).max(1));
                    tokio::select! {
                        _ = shutdown.notified() => return last_heartbeat,
                        _ = changed.changed() => {},
                        _ = sleep_until(due) => {},
                        _ = async {
                            sleep_until(sent + MIN_HEARTBEAT_INTERVAL).await;
                            tokio::select! {
                                _ = active.probe.notified() => {},
                                _ = backup.state.refill.notified() => {},
                            }
                        } => {},
                    }
                }
                Err(err) => {
                    core_metrics().metaserver_heartbeat_failures.add(1, &[]);
                    if err.code() == Code::FailedPrecondition {
                        core_metrics().metaserver_session_resets.add(1, &[]);
                    }
                    if failed == 0 {
                        warn!("MetaServer discovery or heartbeat failed: {err}");
                    }
                    // Backpressure tells us the leader is reachable. Preserve
                    // its read path while backing off the next heartbeat.
                    if let Some(active) = &previous
                        && err.code() != Code::ResourceExhausted
                    {
                        self.reset(active);
                        continue;
                    }
                    if previous.is_none() && matches!(discovery, MetaServerDiscovery::Static(_)) {
                        self.0.send_replace(Connection::StandaloneBackoff);
                    }
                    let ms = 100u64 << failed.min(2);
                    failed += 1;
                    tokio::select! {
                        _ = shutdown.notified() => return last_heartbeat,
                        _ = sleep(Duration::from_millis(ms + rand::random_range(0..50))) => {}
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    #[test]
    fn tls_discovery_initializes_the_provider_for_normalized_urls() {
        for url in ["REDISS://localhost", "valkeys://localhost"] {
            assert!(MetaServerDiscovery::redis(url, "test").is_ok());
            assert!(rustls::crypto::CryptoProvider::get_default().is_some());
        }
    }

    #[tokio::test]
    async fn standalone_does_not_cancel_an_in_flight_write_at_the_ha_deadline() {
        let channel = LeaderChannel::new();
        let active = Active::new("http://a:50056", false).unwrap();
        channel.0.send_replace(Connection::Ready(Arc::new(active)));
        let deadline = Instant::now() + Duration::from_millis(10);
        let reply = channel
            .write(deadline, |_| async {
                sleep_until(deadline + Duration::from_millis(20)).await;
                Ok(tonic::Response::new(()))
            })
            .await;
        assert!(reply.is_ok());
    }

    #[tokio::test]
    async fn shared_deadline_limits_the_first_ha_write_even_with_a_ready_channel() {
        let channel = LeaderChannel::new();
        let active = Active::new("http://a:50056", true).unwrap();
        channel.0.send_replace(Connection::Ready(Arc::new(active)));
        let expired = channel
            .write::<(), _>(Instant::now(), |_| async {
                panic!("expired write started")
            })
            .await;
        assert_eq!(expired.unwrap_err().code(), Code::DeadlineExceeded);
        let stalled = channel.write::<(), _>(Instant::now() + Duration::from_millis(20), |_| {
            std::future::pending()
        });
        let error = timeout(Duration::from_secs(1), stalled)
            .await
            .unwrap()
            .unwrap_err();
        assert_eq!(error.code(), Code::DeadlineExceeded);
    }

    #[tokio::test]
    async fn retry_only_once_after_a_change_of_primary() {
        for (addr, error, expected) in [
            ("a", Status::unavailable("lost reply"), 1),
            ("b", Status::unavailable("lost reply"), 2),
            ("b", Status::deadline_exceeded("timeout"), 2),
            ("b", h2::Error::from(h2::Reason::INTERNAL_ERROR).into(), 2),
            ("b", Status::internal("application failed"), 1),
            ("b", Status::resource_exhausted("busy"), 1),
            ("b", Status::failed_precondition("stale"), 1),
        ] {
            let channel = LeaderChannel::new();
            let publish = |host| {
                let active = Active::new(&format!("http://{host}:50056"), true).unwrap();
                channel.0.send_replace(Connection::Ready(Arc::new(active)));
            };
            publish("a");
            let attempts = Cell::new(0);
            let result = channel
                .write::<(), _>(Instant::now() + WRITE_TIMEOUT, |_| async {
                    attempts.set(attempts.get() + 1);
                    publish(addr);
                    Err(error.clone())
                })
                .await;
            assert!(result.is_err());
            assert_eq!(attempts.get(), expected, "{addr} {error:?}");
        }
    }
}
