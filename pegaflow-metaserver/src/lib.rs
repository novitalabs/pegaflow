pub mod backup;
mod ha;
pub mod http_server;
pub mod metric;
pub mod proto;
pub mod service;
pub mod store;

pub use service::GrpcMetaService;
pub use store::BlockHashStore;

use clap::Parser;
use log::{error, info};
use opentelemetry::global;
use opentelemetry_sdk::metrics::SdkMeterProvider;
use pegaflow_common::grpc::{
    GRPC_SERVER_HTTP2_KEEPALIVE_INTERVAL, GRPC_SERVER_HTTP2_KEEPALIVE_TIMEOUT,
};
use pegaflow_proto::proto::engine::meta_server_server::MetaServerServer;
use prometheus::Registry;
use std::error::Error;
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;
use tokio::signal;
use tokio::sync::watch;
use tonic::transport::Server;

const DEFAULT_SWEEP_INTERVAL_SECS: u64 = 600;

#[derive(Parser, Debug)]
#[command(
    name = "pegaflow-metaserver",
    version,
    about = "PegaFlow MetaServer - manages block hash keys across multi-node instances"
)]
pub struct Cli {
    /// Address to bind, e.g. 0.0.0.0:50056
    #[arg(long, default_value = "127.0.0.1:50056")]
    pub addr: SocketAddr,

    /// HTTP server address for health check and Prometheus metrics.
    #[arg(long, default_value = "0.0.0.0:9092")]
    pub http_addr: SocketAddr,

    /// Redis primary endpoint for HA. Omit for standalone mode.
    #[arg(
        long,
        env = "PEGAFLOW_METASERVER_REDIS_URL",
        hide_env_values = true,
        requires = "ha_cluster"
    )]
    pub redis_url: Option<String>,

    /// Redis namespace shared by all replicas.
    #[arg(long, requires = "redis_url")]
    pub ha_cluster: Option<String>,

    /// gRPC URL reachable from PegaFlow servers. Defaults to http://<addr>.
    #[arg(long, requires = "ha_cluster")]
    pub ha_advertise_addr: Option<String>,

    /// Create an empty HA history once and exit.
    #[arg(long, requires = "ha_cluster")]
    pub ha_init: bool,

    /// Target MiB of new log data per snapshot, recorded once at initialization.
    #[arg(long, requires = "ha_init", value_parser = clap::value_parser!(u32).range(1..))]
    pub ha_snapshot_mib: Option<u32>,

    /// Log level (trace, debug, info, warn, error)
    #[arg(long, default_value = "info")]
    pub log_level: String,

    /// Seconds without heartbeat before a node is hidden from query results.
    #[arg(long, default_value_t = store::DEFAULT_NODE_STALE_SECS)]
    pub node_stale_secs: u64,

    /// Minutes without node activity before lifecycle cleanup (not block age).
    #[arg(long, default_value_t = store::DEFAULT_TTL_MINUTES)]
    pub ttl_minutes: u64,

    /// Seconds between lifecycle sweeps.
    #[arg(long, default_value_t = DEFAULT_SWEEP_INTERVAL_SECS)]
    pub sweep_interval_secs: u64,

    /// Minimum number of live owners before a newly registered block is marked reclaimable.
    #[arg(
        long,
        env = "PEGAFLOW_METASERVER_MIN_RECLAIMABLE_OWNER_COUNT",
        default_value_t = store::DEFAULT_MIN_RECLAIMABLE_OWNER_COUNT
    )]
    pub min_reclaimable_owner_count: usize,

    /// Let idle pegaflow-servers (no inference instance, e.g. decode nodes)
    /// back up the oldest retained blocks of nodes with an instance.
    #[arg(long, env = "PEGAFLOW_METASERVER_ENABLE_DECODE_BACKUP")]
    pub enable_decode_backup: bool,

    /// Seconds a node must report no instance before it becomes a backup target.
    #[arg(long, default_value_t = backup::DEFAULT_TARGET_DELAY_SECS)]
    pub backup_target_delay_secs: u64,
}

fn init_metrics() -> Result<(SdkMeterProvider, Registry), Box<dyn Error>> {
    let registry = Registry::new();
    let exporter = opentelemetry_prometheus::exporter()
        .with_registry(registry.clone())
        .build()?;
    let meter_provider = SdkMeterProvider::builder().with_reader(exporter).build();
    global::set_meter_provider(meter_provider.clone());
    info!("Prometheus metrics exporter enabled");

    Ok((meter_provider, registry))
}

/// Wait for OS termination signal (Ctrl+C or SIGTERM), then notify dependents.
async fn shutdown_signal(shutdown: watch::Sender<bool>) {
    let ctrl_c = async {
        signal::ctrl_c()
            .await
            .expect("failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        signal::unix::signal(signal::unix::SignalKind::terminate())
            .expect("failed to install signal handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {
            info!("Received Ctrl+C, initiating shutdown");
        }
        _ = terminate => {
            info!("Received SIGTERM, initiating shutdown");
        }
    }

    shutdown.send_replace(true);
}

fn validate_advertisement(addr: &str) -> Result<(), Box<dyn Error>> {
    let uri: tonic::codegen::http::Uri = addr.parse()?;
    let host = uri.host().unwrap_or_default().trim_matches(['[', ']']);
    if uri.scheme_str() != Some("http")
        || host.is_empty()
        || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_unspecified())
        || uri.port_u16().is_none_or(|port| port == 0)
    {
        return Err(
            "expected --ha-advertise-addr http://host:port with a concrete host and nonzero port"
                .into(),
        );
    }
    Ok(())
}

/// Run the MetaServer gRPC service
pub async fn run() -> Result<(), Box<dyn Error>> {
    let cli = Cli::parse();
    pegaflow_common::logging::init_stderr(&cli.log_level);
    info!(
        "Starting pegaflow-metaserver v{}",
        env!("CARGO_PKG_VERSION")
    );

    info!("Starting PegaFlow MetaServer");
    info!("Binding to address: {}", cli.addr);
    let ttl_secs = cli
        .ttl_minutes
        .checked_mul(60)
        .ok_or("ttl-minutes is too large")?;
    if cli.ttl_minutes == 0 {
        return Err("ttl-minutes must be greater than 0".into());
    }
    if cli.sweep_interval_secs == 0 {
        return Err("sweep-interval-secs must be greater than 0".into());
    }
    if cli.min_reclaimable_owner_count < 2 {
        return Err("min-reclaimable-owner-count must be at least 2".into());
    }
    if ttl_secs < cli.node_stale_secs {
        return Err(format!(
            "ttl-minutes ({}) must be >= node-stale-secs ({})",
            cli.ttl_minutes, cli.node_stale_secs
        )
        .into());
    }

    info!(
        "Node lifecycle: stale_after={}s manual_cleanup_age=1h sweep_interval={}s node_ttl_minutes={} min_reclaimable_owner_count={}",
        cli.node_stale_secs,
        cli.sweep_interval_secs,
        cli.ttl_minutes,
        cli.min_reclaimable_owner_count
    );

    // Initialize metrics
    let (meter_provider, prometheus_registry) = init_metrics()?;

    let store = Arc::new(BlockHashStore::with_config(store::StoreConfig {
        node_stale_after: Duration::from_secs(cli.node_stale_secs),
        ttl: Duration::from_secs(ttl_secs),
        min_reclaimable_owner_count: cli.min_reclaimable_owner_count,
    }));

    let backup_delay = cli
        .enable_decode_backup
        .then(|| Duration::from_secs(cli.backup_target_delay_secs));
    let (meta, replica) = match (&cli.redis_url, &cli.ha_cluster) {
        (Some(url), Some(cluster)) => {
            let advertise = cli
                .ha_advertise_addr
                .clone()
                .unwrap_or_else(|| format!("http://{}", cli.addr));
            if !cli.ha_init {
                if cli.addr.ip().is_unspecified() && cli.ha_advertise_addr.is_none() {
                    return Err("set --ha-advertise-addr when binding a wildcard address".into());
                }
                validate_advertisement(&advertise)?;
            }
            let Some((meta, task)) = ha::Metadata::open(
                store.clone(),
                url,
                cluster,
                cli.ha_init
                    .then(|| u64::from(cli.ha_snapshot_mib.unwrap_or(256)) << 20),
                advertise,
                backup_delay,
            )
            .await?
            else {
                return Ok(());
            };
            (meta, Some(task))
        }
        _ => (ha::Metadata::standalone(store.clone(), backup_delay), None),
    };

    // Register store observable gauges
    metric::register_store_gauges(&store);

    let meta = Arc::new(meta);
    if let Some(delay) = backup_delay {
        info!("Decode backup enabled: target_delay={delay:?}");
        metric::register_backup_gauges(&meta, delay);
    }

    let result = serve(cli, prometheus_registry, meta).await;
    if let Some(task) = replica {
        task.await?;
    }
    if let Err(err) = meter_provider.shutdown() {
        error!("Failed to shutdown metrics provider: {err}");
    }
    result?;
    info!("MetaServer shut down gracefully");
    Ok(())
}

async fn serve(
    cli: Cli,
    prometheus_registry: Registry,
    meta: Arc<ha::Metadata>,
) -> Result<(), Box<dyn Error>> {
    let shutdown = meta.shutdown.clone();
    let http = http_server::serve(cli.http_addr, prometheus_registry, (*meta).clone()).await?;

    let sweep = {
        let meta = meta.clone();
        let sweep_interval = Duration::from_secs(cli.sweep_interval_secs);
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(sweep_interval);
            loop {
                interval.tick().await;
                if !meta.ready() {
                    continue;
                }
                let stats = match meta.submit(store::Change::Sweep).await {
                    Ok(reply) => reply.stats,
                    Err(err) => {
                        error!("Node sweep failed: {err}");
                        continue;
                    }
                };
                if !stats.is_empty() {
                    metric::record_sweep(stats);
                    info!(
                        "Node sweep: removed keys={} owners={} nodes={}, {} keys remaining",
                        stats.removed_keys,
                        stats.removed_owners,
                        stats.removed_nodes,
                        meta.store.entry_count()
                    );
                }
            }
        })
    };

    // Create the gRPC service
    let service = GrpcMetaService::from_metadata(meta);

    info!("MetaServer initialized successfully");
    info!("Listening on {}", cli.addr);

    // Start the gRPC server
    let server_future = Server::builder()
        .http2_keepalive_interval(Some(GRPC_SERVER_HTTP2_KEEPALIVE_INTERVAL))
        .http2_keepalive_timeout(Some(GRPC_SERVER_HTTP2_KEEPALIVE_TIMEOUT))
        .add_service(MetaServerServer::new(service))
        .serve_with_shutdown(cli.addr, shutdown_signal(shutdown.clone()));

    let result = server_future.await;
    sweep.abort();
    // Also wake the HTTP server if gRPC fails to bind.
    shutdown.send_replace(true);
    http.await?;
    result?;
    Ok(())
}

#[test]
fn ha_advertisement_requires_a_host_and_a_nonzero_port() {
    for addr in [
        "http://meta:50056",
        "http://127.0.0.1:50056",
        "http://[::1]:50056",
    ] {
        assert!(validate_advertisement(addr).is_ok(), "{addr}");
    }
    for addr in [
        "http://:50056",
        "http://0.0.0.0:50056",
        "http://[::]:50056",
        "http://meta",
        "http://127.0.0.1:0",
        "http://meta:65536",
        "http://meta:bad",
        "https://meta:50056",
    ] {
        assert!(validate_advertisement(addr).is_err(), "{addr}");
    }
}
