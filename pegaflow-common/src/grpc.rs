use std::time::Duration;

// Neon storage_broker client defaults.
pub const GRPC_CONNECT_TIMEOUT: Duration = Duration::from_millis(5000);
pub const GRPC_CLIENT_HTTP2_KEEPALIVE_INTERVAL: Duration = Duration::from_millis(5000);

// Neon pageserver gRPC server defaults.
pub const GRPC_SERVER_HTTP2_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(30);
pub const GRPC_SERVER_HTTP2_KEEPALIVE_TIMEOUT: Duration = Duration::from_secs(20);

pub const DEFAULT_METASERVER_CLUSTER: &str = "default";

/// Read-only discovery key. The lease token lives in a separate private key.
pub fn metaserver_leader_key(cluster: &str) -> Result<String, &'static str> {
    if cluster.is_empty() || cluster.contains(['{', '}']) {
        return Err("invalid MetaServer cluster name");
    }
    Ok(format!("pf:{{{cluster}}}:leader"))
}
