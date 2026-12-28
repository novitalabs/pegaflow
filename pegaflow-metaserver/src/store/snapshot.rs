//! Only the standby apply loop may freeze or install an image. Serialize
//! directly to bytes so a snapshot never needs a second copy of the maps.
use std::sync::atomic::Ordering;

use anyhow::{Result, ensure};
use bincode::{borrow_decode_from_slice, config::standard, encode_into_std_write};

use super::{Arc, BlockHashStore, BlockKey, HashMap, NodeRecord, OwnerRecord, Uuid};

impl BlockHashStore {
    pub(crate) fn freeze(&self, cancelled: impl Fn() -> bool) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        let header = (
            self.reconcile_needed.load(Ordering::Acquire),
            self.nodes.len(),
            self.blocks.len(),
        );
        encode_into_std_write(header, &mut out, standard())?;
        for node in &self.nodes {
            let record = (
                node.key().as_ref(),
                node.node_id.as_bytes(),
                node.last_seen,
                node.idle_since,
            );
            encode_into_std_write(record, &mut out, standard())?;
        }
        for (i, entry) in self.blocks.iter().enumerate() {
            if i % 8192 == 0 {
                ensure!(!cancelled(), "snapshot cancelled");
            }
            let key = entry.key();
            encode_into_std_write(
                (&key.namespace, &key.hash, entry.len()),
                &mut out,
                standard(),
            )?;
            for (node, owner) in entry.value() {
                let record = (
                    node.as_ref(),
                    owner.node_id.as_bytes(),
                    owner.key_register_time,
                );
                encode_into_std_write(record, &mut out, standard())?;
            }
        }
        Ok(out)
    }

    pub(crate) fn install(&self, mut data: &[u8]) -> Result<()> {
        self.clear_blocks();
        self.nodes.clear();
        let ((reconcile, nodes, blocks), used): ((bool, usize, usize), _) =
            borrow_decode_from_slice(data, standard())?;
        data = &data[used..];
        self.reconcile_needed.store(reconcile, Ordering::Release);
        for _ in 0..nodes {
            let ((node, id, last_seen, idle_since), used) =
                borrow_decode_from_slice(data, standard())?;
            data = &data[used..];
            self.nodes.insert(
                node,
                NodeRecord {
                    node_id: Uuid::from_bytes(id),
                    last_seen,
                    idle_since,
                },
            );
        }
        for _ in 0..blocks {
            let ((ns, hash, count), used): ((String, Vec<u8>, usize), _) =
                borrow_decode_from_slice(data, standard())?;
            data = &data[used..];
            let mut owners = HashMap::with_capacity(count);
            for _ in 0..count {
                let ((node, id, key_register_time), used) =
                    borrow_decode_from_slice(data, standard())?;
                data = &data[used..];
                let node: &str = node;
                let name = self
                    .nodes
                    .get(node)
                    .map_or_else(|| Arc::from(node), |n| n.key().clone());
                owners.insert(
                    name,
                    OwnerRecord {
                        node_id: Uuid::from_bytes(id),
                        key_register_time,
                    },
                );
            }
            self.blocks.insert(BlockKey::new(ns, hash), owners);
            self.redundancy.adjust(0, count as u64);
        }
        ensure!(data.is_empty(), "trailing snapshot data");
        Ok(())
    }
}
