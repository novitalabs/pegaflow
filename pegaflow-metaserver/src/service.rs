use std::sync::Arc;
use std::time::Instant;

use log::debug;
use tonic::{Request, Response, Status, async_trait};
use uuid::Uuid;

use crate::backup::{self, BackupPlanner};
use crate::ha::Metadata;
use crate::metric::{record_batch_size, record_rpc_result};
use crate::proto::engine::meta_server_server::MetaServer;
use crate::proto::engine::{
    FetchSegment, HeartbeatNodeRequest, HeartbeatNodeResponse, InsertBlockHashesRequest,
    InsertBlockHashesResponse, PullBackupPlanRequest, PullBackupPlanResponse,
    QueryPrefixBlocksRequest, QueryPrefixBlocksResponse, RemoveBlockHashesRequest,
    RemoveBlockHashesResponse, ResponseStatus, UnregisterNodeRequest, UnregisterNodeResponse,
};
use crate::store::{BlockHashStore, Change, PrefixEntry};

fn plan_fetch_segments(
    entries: &[PrefixEntry],
    exclude_node: &str,
) -> Result<Vec<FetchSegment>, &'static str> {
    let mut segments = Vec::new();
    let mut offset = 0usize;

    while offset < entries.len() {
        let mut best: Option<(&str, usize)> = None;
        for candidate in &entries[offset].nodes {
            let candidate = candidate.as_ref();
            if candidate == exclude_node {
                continue;
            }

            let end = entries[offset..]
                .iter()
                .take_while(|entry| entry.nodes.iter().any(|node| node.as_ref() == candidate))
                .count()
                + offset;

            if best.is_none_or(|(best_node, best_end)| {
                end > best_end || (end == best_end && candidate < best_node)
            }) {
                best = Some((candidate, end));
            }
        }

        let Some((node, end)) = best else {
            break;
        };
        let block_count =
            u32::try_from(end - offset).map_err(|_| "fetch segment block count exceeds uint32")?;
        segments.push(FetchSegment {
            node: node.to_string(),
            block_count,
        });
        offset = end;
    }

    Ok(segments)
}

#[derive(Clone)]
pub struct GrpcMetaService {
    meta: Arc<Metadata>,
}

impl GrpcMetaService {
    pub fn new(store: Arc<BlockHashStore>) -> Self {
        Self::from_metadata(Arc::new(Metadata::standalone(store, None)))
    }

    pub(crate) fn from_metadata(meta: Arc<Metadata>) -> Self {
        Self { meta }
    }

    /// Refresh local backup candidates after accepting the heartbeat.
    fn backup_heartbeat(
        &self,
        planner: &BackupPlanner,
        req: HeartbeatNodeRequest,
        response: &mut HeartbeatNodeResponse,
    ) {
        response.backup_enabled = true;
        let roles = planner.roles(&self.meta.store);
        response.backup_target = roles.is_target(&req.node);
        if !req.has_instance {
            planner.forget_source(&req.node);
            return;
        }
        response.backed_hashes =
            planner.report(&self.meta.store, &roles, &req.node, req.backup_candidates);
    }

    fn ok_status() -> ResponseStatus {
        ResponseStatus {
            ok: true,
            message: String::new(),
        }
    }

    fn error_status(message: String) -> ResponseStatus {
        ResponseStatus { ok: false, message }
    }

    fn parse_node_id(node_id: &str) -> Result<Uuid, Status> {
        Uuid::parse_str(node_id)
            .map_err(|e| Status::invalid_argument(format!("invalid node_id: {e}")))
    }
}

#[async_trait]
impl MetaServer for GrpcMetaService {
    async fn heartbeat_node(
        &self,
        request: Request<HeartbeatNodeRequest>,
    ) -> Result<Response<HeartbeatNodeResponse>, Status> {
        let start = Instant::now();
        let req = request.into_inner();
        debug!(
            "RPC [heartbeat_node]: node={} node_id={}",
            req.node, req.node_id
        );
        let result = async {
            let node_id = Self::parse_node_id(&req.node_id)?;
            let term = self.meta.access()?;
            term.submit(Change::Heartbeat {
                node: req.node.clone(),
                node_id,
                has_instance: req.has_instance,
            })
            .await?;
            term.read(|planner| {
                let mut response = HeartbeatNodeResponse {
                    stale_after_secs: self.meta.store.config().node_stale_after.as_secs(),
                    ..HeartbeatNodeResponse::default()
                };
                if let Some(planner) = planner {
                    self.meta.store.validate_session(&req.node, node_id)?;
                    self.backup_heartbeat(planner, req, &mut response);
                }
                Ok(Response::new(response))
            })
        }
        .await;
        record_rpc_result("heartbeat_node", &result, start);
        result
    }

    async fn pull_backup_plan(
        &self,
        request: Request<PullBackupPlanRequest>,
    ) -> Result<Response<PullBackupPlanResponse>, Status> {
        let start = Instant::now();
        let req = request.into_inner();
        let result = self.meta.read(|planner| {
            let node_id = Self::parse_node_id(&req.node_id)?;
            self.meta.store.validate_session(&req.node, node_id)?;
            let Some(planner) = planner else {
                return Ok(Response::new(PullBackupPlanResponse::default()));
            };
            let roles = planner.roles(&self.meta.store);
            let plan = planner
                .plan(&self.meta.store, &roles, &req.node, req.max_bytes)
                .unwrap_or_default();
            debug!(
                "RPC [pull_backup_plan]: target={} source={} namespace={} blocks={}",
                req.node,
                plan.source_node,
                plan.namespace,
                plan.block_hashes.len()
            );
            Ok(Response::new(plan))
        });
        record_rpc_result("pull_backup_plan", &result, start);
        result
    }

    async fn unregister_node(
        &self,
        request: Request<UnregisterNodeRequest>,
    ) -> Result<Response<UnregisterNodeResponse>, Status> {
        let start = Instant::now();
        let req = request.into_inner();
        debug!(
            "RPC [unregister_node]: node={} node_id={}",
            req.node, req.node_id
        );
        let result = async {
            let node_id = Self::parse_node_id(&req.node_id)?;
            let reply = self
                .meta
                .submit(Change::Unregister {
                    node: req.node.clone(),
                    node_id,
                })
                .await?;
            Ok(Response::new(UnregisterNodeResponse {
                removed_owners: reply.stats.removed_owners as u64,
            }))
        }
        .await;
        if let Ok(resp) = &result {
            debug!(
                "RPC [unregister_node]: node={} removed_owners={} in {:?}",
                req.node,
                resp.get_ref().removed_owners,
                start.elapsed()
            );
        }
        record_rpc_result("unregister_node", &result, start);
        result
    }

    async fn insert_block_hashes(
        &self,
        request: Request<InsertBlockHashesRequest>,
    ) -> Result<Response<InsertBlockHashesResponse>, Status> {
        let start = Instant::now();
        let req = request.into_inner();

        debug!(
            "RPC [insert_block_hashes]: namespace={} node={} hashes_count={}",
            req.namespace,
            req.node,
            req.block_hashes.len()
        );

        // Validate request
        if req.block_hashes.is_empty() {
            let result = Ok(Response::new(InsertBlockHashesResponse {
                status: Some(Self::error_status(
                    "block_hashes cannot be empty".to_string(),
                )),
                inserted_count: 0,
                reclaimable_hashes: Vec::new(),
            }));
            record_rpc_result("insert_block_hashes", &result, start);
            return result;
        }

        let node_id = match Self::parse_node_id(&req.node_id) {
            Ok(id) => id,
            Err(status) => {
                let result = Err(status);
                record_rpc_result("insert_block_hashes", &result, start);
                return result;
            }
        };

        record_batch_size("insert_block_hashes", req.block_hashes.len());
        let (inserted_count, reclaimable_hashes) = match self
            .meta
            .submit(Change::Insert {
                namespace: req.namespace,
                hashes: req.block_hashes,
                sequence: req.sequence,
                node: req.node,
                node_id,
            })
            .await
        {
            Ok(reply) => (reply.inserted_count as u64, reply.reclaimable_hashes),
            Err(err) => {
                let result = Err(err);
                record_rpc_result("insert_block_hashes", &result, start);
                return result;
            }
        };

        let elapsed = start.elapsed();
        debug!(
            "RPC [insert_block_hashes]: inserted={} reclaimable={} in {:?}",
            inserted_count,
            reclaimable_hashes.len(),
            elapsed
        );

        let result = Ok(Response::new(InsertBlockHashesResponse {
            status: Some(Self::ok_status()),
            inserted_count,
            reclaimable_hashes,
        }));
        record_rpc_result("insert_block_hashes", &result, start);
        result
    }

    async fn remove_block_hashes(
        &self,
        request: Request<RemoveBlockHashesRequest>,
    ) -> Result<Response<RemoveBlockHashesResponse>, Status> {
        let start = Instant::now();
        let req = request.into_inner();

        debug!(
            "RPC [remove_block_hashes]: namespace={} node={} hashes_count={}",
            req.namespace,
            req.node,
            req.block_hashes.len()
        );

        if req.block_hashes.is_empty() {
            let result = Ok(Response::new(RemoveBlockHashesResponse {
                status: Some(Self::error_status(
                    "block_hashes cannot be empty".to_string(),
                )),
                removed_count: 0,
            }));
            record_rpc_result("remove_block_hashes", &result, start);
            return result;
        }

        let node_id = match Self::parse_node_id(&req.node_id) {
            Ok(id) => id,
            Err(status) => {
                let result = Err(status);
                record_rpc_result("remove_block_hashes", &result, start);
                return result;
            }
        };

        record_batch_size("remove_block_hashes", req.block_hashes.len());
        let removed = match self
            .meta
            .submit(Change::Remove {
                namespace: req.namespace,
                hashes: req.block_hashes,
                sequence: req.sequence,
                node: req.node,
                node_id,
            })
            .await
        {
            Ok(reply) => reply.stats.removed_owners,
            Err(err) => {
                let result = Err(err);
                record_rpc_result("remove_block_hashes", &result, start);
                return result;
            }
        };

        let elapsed = start.elapsed();
        debug!(
            "RPC [remove_block_hashes]: removed={} hashes in {:?}",
            removed, elapsed
        );

        let result = Ok(Response::new(RemoveBlockHashesResponse {
            status: Some(Self::ok_status()),
            removed_count: removed as u64,
        }));
        record_rpc_result("remove_block_hashes", &result, start);
        result
    }

    /// Build an ordered plan that covers the longest remotely available prefix.
    async fn query_prefix_blocks(
        &self,
        request: Request<QueryPrefixBlocksRequest>,
    ) -> Result<Response<QueryPrefixBlocksResponse>, Status> {
        let start = Instant::now();
        let req = request.into_inner();

        debug!(
            "RPC [query_prefix_blocks]: namespace={} hashes_count={}",
            req.namespace,
            req.block_hashes.len()
        );

        let result = self.meta.read(|planner| {
            if req.block_hashes.is_empty() {
                return Err(Status::invalid_argument("block_hashes cannot be empty"));
            }

            // Prefix: entries up to the first globally-missing hash. Members:
            // every hash a peer other than the requester holds, with its index.
            let (existing, found) = if req.members {
                let (found, existing): (Vec<u32>, Vec<PrefixEntry>) = self
                    .meta
                    .store
                    .query_members(&req.namespace, &req.block_hashes)
                    .into_iter()
                    .filter(|(_, e)| e.nodes.iter().any(|n| n.as_ref() != req.exclude_node))
                    .map(|(i, e)| (i as u32, e))
                    .unzip();
                (existing, found)
            } else {
                let existing = self
                    .meta
                    .store
                    .query_prefix(&req.namespace, &req.block_hashes);
                (existing, Vec::new())
            };

            debug!(
                "RPC [query_prefix_blocks]: namespace={} members={} found={}/{} in {:?}",
                req.namespace,
                req.members,
                existing.len(),
                req.block_hashes.len(),
                start.elapsed()
            );

            let segments = plan_fetch_segments(&existing, &req.exclude_node)
                .map_err(Status::invalid_argument)?;
            if !segments.is_empty()
                && let Some(planner) = planner
            {
                let roles = planner.roles(&self.meta.store);
                for segment in &segments {
                    if roles.is_target(&segment.node) {
                        backup::record_recall(
                            &req.exclude_node,
                            &segment.node,
                            u64::from(segment.block_count),
                        );
                    }
                }
            }

            Ok(Response::new(QueryPrefixBlocksResponse { segments, found }))
        });
        record_rpc_result("query_prefix_blocks", &result, start);
        result
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::store::BlockHashStore;
    use crate::store::command::Command;

    fn make_service() -> GrpcMetaService {
        GrpcMetaService::new(Arc::new(BlockHashStore::new()))
    }

    async fn heartbeat_node(svc: &GrpcMetaService, node: &str) -> String {
        let node_id = Uuid::new_v4().to_string();
        svc.heartbeat_node(Request::new(HeartbeatNodeRequest {
            node: node.into(),
            node_id: node_id.clone(),
            ..HeartbeatNodeRequest::default()
        }))
        .await
        .unwrap();
        node_id
    }

    #[tokio::test]
    async fn test_insert_block_hashes_returns_new_third_owner_hashes() {
        let svc = make_service();
        let hashes = vec![vec![1], vec![2], vec![1]];

        for (node, expected) in [
            ("node-a", vec![]),
            ("node-b", vec![]),
            ("node-c", vec![vec![1], vec![2]]),
        ] {
            let node_id = heartbeat_node(&svc, node).await;
            let response = svc
                .insert_block_hashes(Request::new(InsertBlockHashesRequest {
                    sequence: 1,
                    namespace: "ns".into(),
                    block_hashes: hashes.clone(),
                    node: node.into(),
                    node_id,
                }))
                .await
                .unwrap()
                .into_inner();

            assert_eq!(response.inserted_count, hashes.len() as u64);
            assert_eq!(response.reclaimable_hashes, expected);
        }
    }

    #[tokio::test]
    async fn test_remove_block_hashes_own_blocks() {
        let svc = make_service();
        let node_id = heartbeat_node(&svc, "node-a").await;

        // Insert
        svc.insert_block_hashes(Request::new(InsertBlockHashesRequest {
            sequence: 1,
            namespace: "ns".into(),
            block_hashes: vec![vec![1, 2, 3]],
            node: "node-a".into(),
            node_id: node_id.clone(),
        }))
        .await
        .unwrap();

        // Remove with matching owner
        let resp = svc
            .remove_block_hashes(Request::new(RemoveBlockHashesRequest {
                sequence: 2,
                namespace: "ns".into(),
                block_hashes: vec![vec![1, 2, 3]],
                node: "node-a".into(),
                node_id,
            }))
            .await
            .unwrap()
            .into_inner();

        assert!(resp.status.unwrap().ok);
        assert_eq!(resp.removed_count, 1);

        // Verify gone
        let query_resp = svc
            .query_prefix_blocks(Request::new(QueryPrefixBlocksRequest {
                namespace: "ns".into(),
                block_hashes: vec![vec![1, 2, 3]],
                exclude_node: String::new(),
                members: false,
            }))
            .await
            .unwrap()
            .into_inner();
        assert!(query_resp.segments.is_empty());
    }

    #[tokio::test]
    async fn test_remove_block_hashes_wrong_owner_is_noop() {
        let svc = make_service();
        let node_b_id = heartbeat_node(&svc, "node-b").await;
        let node_a_id = heartbeat_node(&svc, "node-a").await;

        svc.insert_block_hashes(Request::new(InsertBlockHashesRequest {
            sequence: 1,
            namespace: "ns".into(),
            block_hashes: vec![vec![1, 2, 3]],
            node: "node-b".into(),
            node_id: node_b_id,
        }))
        .await
        .unwrap();

        // Remove with non-matching owner
        let resp = svc
            .remove_block_hashes(Request::new(RemoveBlockHashesRequest {
                sequence: 2,
                namespace: "ns".into(),
                block_hashes: vec![vec![1, 2, 3]],
                node: "node-a".into(),
                node_id: node_a_id,
            }))
            .await
            .unwrap()
            .into_inner();

        assert!(resp.status.unwrap().ok);
        assert_eq!(resp.removed_count, 0);

        // Verify still present
        let query_resp = svc
            .query_prefix_blocks(Request::new(QueryPrefixBlocksRequest {
                namespace: "ns".into(),
                block_hashes: vec![vec![1, 2, 3]],
                exclude_node: String::new(),
                members: false,
            }))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(query_resp.segments.len(), 1);
    }

    #[tokio::test]
    async fn test_remove_block_hashes_empty_request_returns_error() {
        let svc = make_service();
        let node_id = heartbeat_node(&svc, "node-a").await;

        let resp = svc
            .remove_block_hashes(Request::new(RemoveBlockHashesRequest {
                sequence: 2,
                namespace: "ns".into(),
                block_hashes: vec![],
                node: "node-a".into(),
                node_id,
            }))
            .await
            .unwrap()
            .into_inner();

        assert!(!resp.status.unwrap().ok);
        assert_eq!(resp.removed_count, 0);
    }

    #[tokio::test]
    async fn test_heartbeat_node_accepts_current_session() {
        let svc = make_service();
        let node_id = heartbeat_node(&svc, "node-a").await;

        let resp = svc
            .heartbeat_node(Request::new(HeartbeatNodeRequest {
                node: "node-a".into(),
                node_id,
                ..HeartbeatNodeRequest::default()
            }))
            .await
            .unwrap()
            .into_inner();

        assert_eq!(resp.stale_after_secs, 30);
    }

    #[tokio::test]
    async fn backup_pull_and_query_do_not_revive_a_stale_node() {
        let svc = make_service();
        let node_id = Uuid::new_v4();
        for change in [
            Change::Heartbeat {
                node: "a".into(),
                node_id,
                has_instance: true,
            },
            Change::Insert {
                sequence: 1,
                node: "a".into(),
                node_id,
                namespace: "ns".into(),
                hashes: vec![vec![1]],
            },
        ] {
            svc.meta
                .store
                .apply(Command {
                    at: Duration::ZERO,
                    change,
                })
                .unwrap();
        }
        let query = QueryPrefixBlocksRequest {
            namespace: "ns".into(),
            block_hashes: vec![vec![1]],
            exclude_node: "b".into(),
            members: false,
        };
        let result = svc
            .query_prefix_blocks(Request::new(query.clone()))
            .await
            .unwrap();
        assert!(result.get_ref().segments.is_empty());
        assert_eq!(svc.meta.store.node_counts(), (0, 1));

        let plan = svc
            .pull_backup_plan(Request::new(PullBackupPlanRequest {
                node: "a".into(),
                node_id: node_id.to_string(),
                max_bytes: 1024,
            }))
            .await
            .unwrap();
        assert_eq!(plan.into_inner(), PullBackupPlanResponse::default());
        assert_eq!(svc.meta.store.node_counts(), (0, 1));
        let result = svc.query_prefix_blocks(Request::new(query)).await.unwrap();
        assert!(result.get_ref().segments.is_empty());
        let rejected = svc
            .pull_backup_plan(Request::new(PullBackupPlanRequest {
                node: "a".into(),
                node_id: Uuid::new_v4().to_string(),
                max_bytes: 1024,
            }))
            .await
            .unwrap_err();
        assert_eq!(rejected.code(), tonic::Code::FailedPrecondition);
    }

    #[tokio::test]
    async fn test_heartbeat_with_active_different_session_is_rejected() {
        let svc = make_service();
        let old_id = heartbeat_node(&svc, "node-a").await;
        let new_id = Uuid::new_v4().to_string();
        assert_ne!(old_id, new_id);

        let err = svc
            .heartbeat_node(Request::new(HeartbeatNodeRequest {
                node: "node-a".into(),
                node_id: new_id,
                ..HeartbeatNodeRequest::default()
            }))
            .await
            .unwrap_err();
        assert_eq!(err.code(), tonic::Code::FailedPrecondition);
    }

    #[tokio::test]
    async fn test_old_session_insert_is_rejected_after_stale_takeover() {
        let store = Arc::new(BlockHashStore::with_config(crate::store::StoreConfig {
            node_stale_after: std::time::Duration::ZERO,
            ttl: std::time::Duration::from_secs(60),
            ..crate::store::StoreConfig::default()
        }));
        let svc = GrpcMetaService::new(store);
        let old_id = heartbeat_node(&svc, "node-a").await;
        let new_id = heartbeat_node(&svc, "node-a").await;
        assert_ne!(old_id, new_id);

        let err = svc
            .insert_block_hashes(Request::new(InsertBlockHashesRequest {
                sequence: 1,
                namespace: "ns".into(),
                block_hashes: vec![vec![1]],
                node: "node-a".into(),
                node_id: old_id,
            }))
            .await
            .unwrap_err();

        assert_eq!(err.code(), tonic::Code::FailedPrecondition);
    }

    #[tokio::test]
    async fn test_unregister_node_removes_matching_owners() {
        let svc = make_service();
        let node_id = heartbeat_node(&svc, "node-a").await;

        svc.insert_block_hashes(Request::new(InsertBlockHashesRequest {
            sequence: 1,
            namespace: "ns".into(),
            block_hashes: vec![vec![1], vec![2]],
            node: "node-a".into(),
            node_id: node_id.clone(),
        }))
        .await
        .unwrap();

        let resp = svc
            .unregister_node(Request::new(UnregisterNodeRequest {
                node: "node-a".into(),
                node_id,
            }))
            .await
            .unwrap()
            .into_inner();

        assert_eq!(resp.removed_owners, 2);

        let query_resp = svc
            .query_prefix_blocks(Request::new(QueryPrefixBlocksRequest {
                namespace: "ns".into(),
                block_hashes: vec![vec![1]],
                exclude_node: String::new(),
                members: false,
            }))
            .await
            .unwrap()
            .into_inner();
        assert!(query_resp.segments.is_empty());
    }

    #[tokio::test]
    async fn test_query_prefix_blocks_shared_prefix_multi_owner() {
        let svc = make_service();
        let namespace = "model-a";

        let h1 = vec![1];
        let h2 = vec![2];
        let h3 = vec![3];
        let h4 = vec![4];
        let h5 = vec![5];

        let node_a = "node-a:50055";
        let node_b = "node-b:50055";
        let node_a_id = heartbeat_node(&svc, node_a).await;
        let node_b_id = heartbeat_node(&svc, node_b).await;

        svc.insert_block_hashes(Request::new(InsertBlockHashesRequest {
            sequence: 1,
            namespace: namespace.into(),
            block_hashes: vec![h1.clone(), h2.clone(), h3.clone(), h4.clone()],
            node: node_a.into(),
            node_id: node_a_id,
        }))
        .await
        .unwrap();

        svc.insert_block_hashes(Request::new(InsertBlockHashesRequest {
            sequence: 1,
            namespace: namespace.into(),
            block_hashes: vec![h1.clone(), h2.clone(), h3.clone(), h5],
            node: node_b.into(),
            node_id: node_b_id,
        }))
        .await
        .unwrap();

        let response = svc
            .query_prefix_blocks(Request::new(QueryPrefixBlocksRequest {
                namespace: namespace.into(),
                block_hashes: vec![h1, h2, h3, h4],
                exclude_node: String::new(),
                members: false,
            }))
            .await
            .unwrap()
            .into_inner();

        let segments: Vec<(String, u32)> = response
            .segments
            .into_iter()
            .map(|entry| (entry.node, entry.block_count))
            .collect();

        assert_eq!(segments, vec![(node_a.to_string(), 4)]);
    }

    #[tokio::test]
    async fn test_query_members_skips_missing_and_requester_only_hashes() {
        let svc = make_service();
        let (node_a, me) = ("node-a:50055", "me:50055");
        for (node, hashes) in [(node_a, vec![vec![1], vec![3]]), (me, vec![vec![4]])] {
            let node_id = heartbeat_node(&svc, node).await;
            svc.insert_block_hashes(Request::new(InsertBlockHashesRequest {
                sequence: 1,
                namespace: "ns".into(),
                block_hashes: hashes,
                node: node.into(),
                node_id,
            }))
            .await
            .unwrap();
        }

        let response = svc
            .query_prefix_blocks(Request::new(QueryPrefixBlocksRequest {
                namespace: "ns".into(),
                block_hashes: vec![vec![1], vec![2], vec![3], vec![4]],
                exclude_node: me.into(),
                members: true,
            }))
            .await
            .unwrap()
            .into_inner();

        assert_eq!(response.found, vec![0, 2]);
        let segments: Vec<(String, u32)> = response
            .segments
            .into_iter()
            .map(|s| (s.node, s.block_count))
            .collect();
        assert_eq!(segments, vec![(node_a.to_string(), 2)]);
    }

    fn prefix_entry(hash: u8, nodes: &[&str]) -> PrefixEntry {
        PrefixEntry {
            block_hash: vec![hash],
            nodes: nodes.iter().map(|node| Arc::<str>::from(*node)).collect(),
        }
    }

    fn planned(entries: &[PrefixEntry], exclude_node: &str) -> Vec<(String, u32)> {
        plan_fetch_segments(entries, exclude_node)
            .expect("small test plan should fit uint32")
            .into_iter()
            .map(|segment| (segment.node, segment.block_count))
            .collect()
    }

    #[test]
    fn planner_combines_fragmented_remote_prefix() {
        let entries = vec![
            prefix_entry(1, &["node-a"]),
            prefix_entry(2, &["node-a"]),
            prefix_entry(3, &["node-b"]),
            prefix_entry(4, &["node-b"]),
        ];

        assert_eq!(
            planned(&entries, "requester"),
            vec![("node-a".into(), 2), ("node-b".into(), 2)]
        );
    }

    #[test]
    fn planner_chooses_farthest_owner_and_stable_tie_break() {
        let entries = vec![
            prefix_entry(1, &["node-c", "node-b", "node-a"]),
            prefix_entry(2, &["node-c", "node-b", "node-a"]),
            prefix_entry(3, &["node-c"]),
        ];

        assert_eq!(planned(&entries, "requester"), vec![("node-c".into(), 3)]);
        assert_eq!(
            planned(&entries[..2], "requester"),
            vec![("node-a".into(), 2)]
        );
    }

    #[test]
    fn planner_excludes_requester_and_stops_at_remote_gap() {
        let entries = vec![
            prefix_entry(1, &["requester", "node-a"]),
            prefix_entry(2, &["requester"]),
            prefix_entry(3, &["node-b"]),
        ];

        assert_eq!(planned(&entries, "requester"), vec![("node-a".into(), 1)]);
    }

    #[test]
    fn planner_keeps_single_owner_prefix_in_one_segment() {
        let entries = vec![
            prefix_entry(1, &["node-a"]),
            prefix_entry(2, &["node-a"]),
            prefix_entry(3, &["node-a"]),
        ];

        assert_eq!(planned(&entries, "requester"), vec![("node-a".into(), 3)]);
    }
}
