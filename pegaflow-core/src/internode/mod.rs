//! Inter-node communication module for PegaFlow.

pub(crate) mod metaserver_client;
pub(crate) mod p2p_service;

pub use metaserver_client::{
    DEFAULT_BACKUP_MAX_CANDIDATES, DEFAULT_METASERVER_QUEUE_DEPTH, MetaServerClient,
    MetaServerClientConfig, MetaServerDiscovery,
};
pub use p2p_service::P2pTransferService;
