// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright Zilliz

//! Delta snapshot schema and per-Add fingerprint inputs.

use std::collections::HashMap;

use anyhow::Result;
use delta_kernel::SnapshotRef;
use delta_kernel::actions::deletion_vector::DeletionVectorDescriptor;
use delta_kernel::schema::StructType;
use url::Url;

use crate::fingerprint::Fingerprint;

pub(crate) struct DeltaFingerprint(Fingerprint);

impl DeltaFingerprint {
    pub(crate) fn new(snapshot: &SnapshotRef, root: &Url, physical: &StructType) -> Result<Self> {
        let config = snapshot.table_configuration();
        Ok(Self(Fingerprint::new(
            "deltalake",
            (root.as_str(), config.metadata().id()),
            (
                (snapshot.schema().as_ref(), physical),
                config.column_mapping_mode(),
                config.logical_partition_columns(),
            ),
        )?))
    }

    pub(crate) fn calculate(
        &self,
        location: &Url,
        file_size: u64,
        partitions: &HashMap<String, String>,
        deletion: Option<&DeleteIdentity>,
        rows: u64,
    ) -> Result<String> {
        Ok(self
            .0
            .file((location.as_str(), file_size, partitions), deletion, rows)?)
    }
}

#[derive(serde::Serialize)]
pub(crate) enum DeleteIdentity {
    Inline(String),
    External {
        path: String,
        offset: Option<i32>,
        size: i32,
    },
}

impl DeleteIdentity {
    pub(crate) fn new(descriptor: DeletionVectorDescriptor, location: Option<Url>) -> Self {
        match location {
            Some(location) => Self::External {
                path: location.into(),
                // Kernel distinguishes an omitted offset from explicit zero.
                offset: descriptor.offset,
                size: descriptor.size_in_bytes,
            },
            None => Self::Inline(descriptor.path_or_inline_dv),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deltalake_bridgeimpl::validate_deletion_location;
    use crate::deltalake_ffi::DeltaFilesystemBinding;
    use crate::deltalake_object_store::DeltaPathBinding;
    use delta_kernel::scan::state::DvInfo;
    use serde_json::json;

    #[test]
    fn schema_includes_comments_and_mapping_but_ignores_map_order() {
        let hash = |schema| {
            Fingerprint::new("deltalake", "source", schema)
                .unwrap()
                .file(["a", "bc"], None::<u64>, 10)
                .unwrap()
        };
        let mut field = json!({"name":"v","type":"long","metadata":{"comment":"text","delta.columnMapping.id":1}});
        let expected = hash(field.clone());
        assert_eq!(
            hash(
                json!({"metadata":{"delta.columnMapping.id":1,"comment":"text"},"type":"long","name":"v"})
            ),
            expected
        );
        for (path, value) in [
            ("/name", json!("renamed")),
            ("/type", json!("string")),
            ("/metadata/delta.columnMapping.id", json!(2)),
        ] {
            let mut changed = field.clone();
            *changed.pointer_mut(path).unwrap() = value;
            assert_ne!(hash(changed), expected);
        }
        field["metadata"]["comment"] = json!("updated");
        assert_ne!(hash(field), expected);
    }

    #[test]
    fn fingerprint_tracks_delta_inline_bytes_and_shared_object_offsets() {
        let root = Url::parse("s3://bucket/table/").unwrap();
        let options = DeltaFilesystemBinding {
            kind: crate::deltalake_ffi::DeltaStorageKind::Remote,
            scheme: "s3".into(),
            authority: "bucket".into(),
            local_root: String::new(),
        };
        let binding = DeltaPathBinding::new(&options, &root).unwrap();
        let field = json!({"name":"id", "type":"long", "nullable":false, "metadata":{}});
        let part = json!({"name":"part", "type":"string", "nullable":true, "metadata":{}});
        let logical = json!({"type":"struct", "fields":[field,part]});
        let physical = json!({"type":"struct", "fields":[field]});
        let fingerprint = DeltaFingerprint(
            Fingerprint::new(
                "deltalake",
                (root.as_str(), "00000000-0000-0000-0000-000000000001"),
                ((logical, physical), "none", ["part"]),
            )
            .unwrap(),
        );
        let hash = |storage: &str, path: &str, offset: Option<i32>, partition: &str| {
            let info = serde_json::from_value::<DvInfo>(json!({"deletion_vector": {
                "storageType": storage, "pathOrInlineDv": path, "offset": offset,
                "sizeInBytes": 4, "cardinality": 1
            }}))
            .unwrap();
            let (_, deletion) = validate_deletion_location(&info, &root, &binding).unwrap();
            fingerprint
                .calculate(
                    &root.join("data.parquet").unwrap(),
                    480,
                    &HashMap::from([("part".into(), partition.into())]),
                    deletion.as_ref(),
                    10,
                )
                .unwrap()
        };
        let path = "s3://bucket/table/deletes.bin";
        let first = hash("p", path, None, "a");
        assert_eq!(
            first,
            "v1:e0b0a186fb8a3b4c5234d3ce0844a29031cc0210b5fac4543ba7d06f981a07e3"
        );
        assert_ne!(first, hash("p", path, Some(0), "a"));
        assert_ne!(first, hash("p", path, Some(1), "a"));
        let absolute = "s3://bucket/table/deletion_vector_00000000-0000-0000-0000-000000000000.bin";
        assert_eq!(
            hash("u", "00000000000000000000", Some(1), "a"),
            hash("p", absolute, Some(1), "a"),
        );
        assert_ne!(first, hash("p", path, Some(8), "a"));
        assert_ne!(first, hash("p", path, None, "b"));
        assert_ne!(hash("i", "00000", None, "a"), hash("i", "00001", None, "a"));
    }
}
